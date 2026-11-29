"""Extract local Silver JSON from one pinned, latest complete Bronze run."""

import hashlib
import json
import re
import uuid
from collections import Counter
from pathlib import Path
from datetime import UTC, datetime

from .collect import latest_complete_run, write_json
from . import observability as obs
from .errors import LLMError
from .validation import VERSION as VALIDATION_VERSION, validate_mentions, editorial_text, RELEVANCE_REASONS, normalize_envelope

PROMPT_VERSION = 'city_mentions_v28'
from .extraction_schema import SCHEMA
from .validation import publication_day
from .enrich import enrich_page, VERSION as ENRICH_VERSION, DATE_POLICY_VERSION
from .cities import CITIES
from .text import VERSION as TEXT_VERSION
from .source_quality import source_quality, review_reasons, VERSION as SOURCE_QUALITY_VERSION
from .taxonomy import VERSION as TAXONOMY_VERSION

def city_prompt(city):
    return (Path(__file__).parent / CITIES[city]['prompt_file']).read_text()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_latest(root, bronze_run=None):
    if bronze_run is None:
        latest = latest_complete_run(root)
        if latest is None:
            raise ValueError(f'No complete Bronze run found in {root}')
        _, folder = latest
    else:
        folder = bronze_run
    folder = folder.resolve()
    files = {'manifest.json': (folder / 'manifest.json').read_bytes()}
    manifest = json.loads(files['manifest.json'])
    run_file = folder / 'run.json'
    reference_date = manifest.get('finished_at')
    if run_file.is_file():
        files['run.json'] = run_file.read_bytes()
        reference_date = json.loads(files['run.json']).get('started_at', reference_date)
    return parse_bronze_pages(folder, manifest, files, reference_date, lambda rel: (folder / rel).read_bytes())


def parse_bronze_pages(folder, manifest, files, reference_date, read_results):
    if manifest.get('status') != 'complete':
        raise ValueError('Selected Bronze run is not complete')
    pages = {}
    for q in manifest['queries']:
        key = q['query_id']
        if q.get('status') != 'complete' or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', key):
            raise ValueError('Invalid query in complete Bronze manifest')
        rel = f'{key}/results.jsonl'
        raw = read_results(rel)
        files[rel] = raw
        for line in raw.decode('utf-8').splitlines():
            row = json.loads(line)
            result = row['result']
            url = result['url']
            full = result.get('raw_content')
            snippet = result.get('content')
            text = full if isinstance(full, str) and full.strip() else snippet
            text = text if isinstance(text, str) else ''
            kind = 'raw_content' if text == full and text.strip() else 'content'
            ref = {'file': rel, 'rank': row['rank']}
            date_source = 'brave_search' if row.get('provider') == 'brave' else 'tavily_search'
            page = pages.setdefault(url, {'url': url, 'published_date_source': date_source, 'references': [], 'text': '', 'text_kind': 'content', 'reference_date': reference_date})
            page['references'].append(ref)
            # Prefer full text over search fragments, then the longest representation.
            if (kind == 'raw_content', len(text)) > (page['text_kind'] == 'raw_content', len(page['text'])):
                page.update(text=text, text_kind=kind, title=result.get('title'),
                            published_date=result.get('published_date') or page.get('published_date'))
            elif not page.get('published_date') and result.get('published_date'):
                page['published_date'] = result['published_date']
    inputs = {name: digest(raw) for name, raw in files.items()}
    return folder, inputs, list(pages.values())


@obs.observe('validate_mentions')
def validate(value, text, *, published_date=None, reference_date=None, city='mexico_city', text_is_plain=False, excluded_event_types=()):
    return validate_mentions(value, text, published_date=published_date, reference_date=reference_date, city=city, text_is_plain=text_is_plain, excluded_event_types=excluded_event_types, allow_unknown_date=city == 'mexico_city')


def matching_complete_run(silver_root, expected):
    matches = []
    for folder in silver_root.glob('*'):
        try:
            manifest = json.loads((folder / 'manifest.json').read_text())
            config = json.loads((folder / 'run.json').read_text())
            if (manifest.get('status') == 'complete'
                    and all(config.get(key) == value for key, value in expected.items())
                    and manifest.get('n_pages_processed') == expected['n_pages']):
                finished = datetime.fromisoformat(manifest['finished_at'].replace('Z', '+00:00'))
                if finished.tzinfo is not None:
                    matches.append((finished, folder))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return max(matches, key=lambda row: (row[0], row[1].name))[1] if matches else None


def reusable_response(silver_root, page_id, fingerprint, *, context=None, allow_rejected=False):
    paths = sorted(silver_root.glob(f'*/{page_id}.json'), reverse=True)
    for path in paths:
        row = json.loads(path.read_text())
        if row.get('request_fingerprint') != fingerprint:
            continue
        if not allow_rejected and (row.get('status') not in {'extracted','not_relevant','insufficient_evidence'} or row.get('rejected_mentions')):
            return None, None
        response_path = path.with_name(page_id + '.response.json')
        if not response_path.is_file():
            continue
        raw = response_path.read_bytes()
        if row.get('response_sha256') != digest(raw):
            continue
        response = json.loads(raw)
        if response.get('finish_reason') == 'stop':
            return response, str(path.parent)
    # Revalidate compatible saved answers after a renderer/validator upgrade.
    if context:
        for path in paths:
            row=json.loads(path.read_text())
            config_path=path.with_name('run.json')
            if not config_path.is_file():
                continue
            config=json.loads(config_path.read_text())
            if not allow_rejected and row.get('validation_version') == VALIDATION_VERSION and row.get('text_processing_version') == TEXT_VERSION:
                continue
            if row.get('request_fingerprint') not in {fingerprint,context['previous_request_fingerprint']}:
                continue
            if any(row.get(key) != context[key] for key in ['text_sha256','published_date','canonical_url','model_requested']):
                continue
            if any(config.get(key) != context[key] for key in ['city','prompt_sha256','response_mode']):
                continue
            response_path=path.with_name(page_id+'.response.json')
            if not response_path.is_file() or row.get('response_sha256') != digest(response_path.read_bytes()):
                continue
            response=json.loads(response_path.read_text())
            if response.get('finish_reason')=='stop':
                return response,str(path.parent)
    return None, None


class IncompleteGeneration(ValueError):
    def __init__(self, response):
        super().__init__('generation_' + str(response.get('finish_reason') or 'unknown'))
        self.response = response


def generate_response(client, prompt, request_data, response_mode, out, page_id):
    text = request_data['source_text']
    # Split long articles with overlap, retaining the entire source for validation.
    chunks = [text] if len(text) <= 60000 else [text[i:i+24000] for i in range(0,len(text),22500)]
    responses = []
    for index, chunk in enumerate(chunks):
        response = client.chat([{'role':'system','content':prompt},
            {'role':'user','content':json.dumps(dict(request_data,source_text=chunk),ensure_ascii=False)}],
            json_object=True,response_schema=SCHEMA if response_mode=='json_schema' else None)
        write_json(out / f'{page_id}.chunk{index:04d}.response.json',response)
        responses.append(response)
        if response['finish_reason'] != 'stop':
            totals={key:sum((r.get('usage') or {}).get(key,0) or 0 for r in responses) for key in ['prompt_tokens','completion_tokens','total_tokens']}
            raise IncompleteGeneration(dict(response,usage=totals,chunk_count=len(responses)))
    if len(responses) == 1:
        return responses[0]
    mentions, statuses, seen = [], [], set()
    relevance_reasons = set()
    insufficient_reasons = set()
    usage = Counter()
    for response in responses:
        value, _ = normalize_envelope(json.loads(response['text']))
        reason = value.get('relevance_reason')
        if reason is not None and (not isinstance(reason, str) or reason not in RELEVANCE_REASONS
                                   or value['status'] != 'not_relevant'):
            raise ValueError('invalid_relevance_reason')
        if reason:
            relevance_reasons.add(reason)
        statuses.append(value['status'])
        if value['status'] == 'insufficient_evidence':
            insufficient_reasons.add(value.get('insufficient_evidence_reason'))
        for mention in value['mentions']:
            key=json.dumps(mention,sort_keys=True,ensure_ascii=False)
            if key not in seen:
                seen.add(key); mentions.append(mention)
        for key in ['prompt_tokens','completion_tokens','total_tokens']:
            usage[key] += (response.get('usage') or {}).get(key,0) or 0
    relevance_reason = (next(iter(relevance_reasons)) if len(relevance_reasons) == 1
                        else 'other_not_relevant' if relevance_reasons else None)
    if mentions or 'insufficient_evidence' in statuses:
        relevance_reason = None
    insufficient_reason = None
    if not mentions and insufficient_reasons:
        insufficient_reason = (next(iter(insufficient_reasons)) if len(insufficient_reasons) == 1
                               else 'multiple_or_unclear')
    return {'text':json.dumps({'relevance_reason':relevance_reason, 'status':'extracted' if mentions else ('insufficient_evidence' if 'insufficient_evidence' in statuses else 'not_relevant'),
                                'insufficient_evidence_reason':insufficient_reason, 'mentions':mentions},ensure_ascii=False),
            'usage':dict(usage),'model':responses[-1]['model'],'response_id':None,
            'finish_reason':'stop','chunk_count':len(chunks)}


def page_failure_kind(row):
    if row.get('provider_code') == 'content_filter' or row.get('finish_reason') == 'content_filter':
        return 'content_filter'
    if row.get('reason') in {'LLMError','ValueError','TypeError','AttributeError','source_too_long','IncompleteGeneration'}:
        return 'technical'
    if row.get('source_quality') == 'incomplete':
        return 'source_incomplete'
    if row.get('rejected_mentions'):
        return 'validation_partial' if row.get('mentions') else 'validation_only'
    if row.get('status') == 'error':
        return 'validation_only'
    if row.get('review_required'):
        return 'review_required'
    return 'none'


@obs.observe('silver.extract_latest')
def extract_latest(client, bronze_root, silver_root, *, limit=None, force=False, city='mexico_city', bronze_run=None, bronze_snapshot=None, stop_on_provider_failure=False, enrich_pages=False, response_mode='json_schema', revalidate_only=False, comparison_id=None, model_variant=None, result_out=None):
    prompt = city_prompt(city)
    excluded_event_types = sorted(set(CITIES[city].get('silver_excluded_event_types', [])))
    if bronze_snapshot is None:
        bronze, inputs, pages = load_latest(bronze_root, bronze_run)
        bronze_city = json.loads((bronze / 'run.json').read_text()).get('city') if (bronze / 'run.json').exists() else None
        if bronze_city and bronze_city != city:
            raise ValueError('Bronze city differs from --city')
    else:
        bronze, inputs, pages = bronze_snapshot
    if limit is not None:
        pages = pages[:limit]
    enrichment_records = {}
    if enrich_pages:
        cache_root = Path(__file__).resolve().parents[2] / 'data/news_feed_aggregation/enrichment' / city
        prepared = []
        for page in pages:
            if page['text_kind'] == 'content' or not page.get('published_date'):
                with obs.span('tavily.extract', run_type='tool', metadata={'city':city,'page_id':digest(page['url'].encode())}) as extract_trace:
                    page, record = enrich_page(page, cache_root, offline=True) if revalidate_only else enrich_page(page, cache_root)
                    extract_trace.outputs = {'status':record['status'],'cache_hit':record.get('cache_hit',False),
                                             'http_status':record.get('http_status'), 'error':record.get('error')}
                    if record['status'] != 'ok':
                        extract_trace.error = record.get('error','EnrichmentUnavailable')
                enrichment_records[digest(page['url'].encode())] = record
            prepared.append(page)
        pages = prepared
    enrichment_hash = digest(json.dumps({k:{field:value for field,value in record.items() if field!='cache_hit'}
                                        for k,record in enrichment_records.items()}, sort_keys=True, ensure_ascii=False).encode())
    expected = {'source_quality_version':SOURCE_QUALITY_VERSION, 'publication_date_policy':DATE_POLICY_VERSION, 'taxonomy_version':TAXONOMY_VERSION, 'text_processing_version':TEXT_VERSION, 'enrichment_sha256': enrichment_hash, 'response_mode': response_mode, 'enrich_pages': enrich_pages, 'city': city, 'prompt_sha256': digest(prompt.encode()), 'bronze_path': str(bronze), 'input_sha256': inputs,
                'prompt_version': PROMPT_VERSION, 'validation_version': VALIDATION_VERSION, 'model_requested': client.model,
                 'limit': limit, 'n_pages': len(pages), 'silver_excluded_event_types': excluded_event_types}
    if comparison_id is not None:
        expected.update(comparison_id=comparison_id,model_variant=model_variant)
    previous = matching_complete_run(silver_root, expected)
    if previous is not None and not force:
        if result_out is not None:
            result_out.update(path=previous.resolve(), reused=True)
        print(f'SKIPPED: matching complete Silver run: {previous}')
        print('Use --force to reprocess with the current validation code.')
        return 0
    run_id = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
    out = silver_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    if result_out is not None:
        result_out.update(path=out.resolve(), reused=False)
    obs.annotate(bronze_run_id=bronze.name, silver_run_id=run_id, comparison_id=comparison_id, model_variant=model_variant,
                 prompt_version=PROMPT_VERSION, validation_version=VALIDATION_VERSION, model_requested=client.model)
    write_json(out / 'run.json', {'source_quality_version':SOURCE_QUALITY_VERSION, 'publication_date_policy':DATE_POLICY_VERSION, 'taxonomy_version':TAXONOMY_VERSION,'comparison_id':comparison_id,'model_variant':model_variant,'text_processing_version':TEXT_VERSION, 'enrichment_sha256': enrichment_hash, 'response_mode': response_mode, 'enrich_pages': enrich_pages, 'revalidate_only':revalidate_only, 'enrichment_version': ENRICH_VERSION if enrich_pages else None, 'city': city, 'prompt_sha256': digest(prompt.encode()), 'bronze_path': str(bronze), 'bronze_run_id': bronze.name,
                                 'trace_id': obs.current_id(),
                                 'input_sha256': inputs, 'prompt_version': PROMPT_VERSION, 'validation_version': VALIDATION_VERSION,
                                  'model_requested': client.model, 'limit': limit, 'silver_excluded_event_types': excluded_event_types,
                                 'force': force,
                                 'n_pages': len(pages), 'started_at': datetime.now(UTC).isoformat()})
    (out / 'prompt.txt').write_text(prompt, encoding='utf-8')
    for page_id, record in enrichment_records.items():
        write_json(out / f'{page_id}.enrichment.json', record)
    rows = []
    stopped_on_provider_failure = False
    print(f'Bronze: {bronze}', flush=True)
    if force:
        print('FORCE: creating a new Silver run; LLM requests will be repeated.', flush=True)
    for page in pages:
        page_id = digest(page['url'].encode())
        row = {'page_id': page_id, 'url': page['url'], 'bronze_references': page['references'],
               'text_kind': page['text_kind'], 'text_sha256': digest(page['text'].encode()),
               'prompt_version': PROMPT_VERSION, 'model_requested': client.model,
               'comparison_id':comparison_id,'model_variant':model_variant, 'published_date': page.get('published_date'), 'published_date_source': page.get('published_date_source'), 'publication_date_policy':DATE_POLICY_VERSION, 'extract_published_date_raw':page.get('extract_published_date_raw'), 'extract_published_date_trusted':False,
               'canonical_url': page.get('canonical_url'), 'validation_version': VALIDATION_VERSION, 'text_processing_version':TEXT_VERSION}
        if page_id in enrichment_records:
            row['enrichment_status'] = enrichment_records[page_id]['status']
        with obs.span('extract_page', metadata={'page_id': page_id,
                                               'prompt_version': PROMPT_VERSION}) as page_trace:
            text = editorial_text(page['text'])
            row['llm_input_text_sha256'] = digest(text.encode())
            (out / f'{page_id}.source.txt').write_text(text,encoding='utf-8')
            quality = source_quality(text, page.get('canonical_url') or page['url'])
            row.update(source_quality=quality['status'], source_quality_reason=quality['reason'],
                       source_content_kind=quality['content_kind'], source_quality_version=SOURCE_QUALITY_VERSION,
                       calendar_items_hint=quality.get('calendar_items_hint',0))
            if quality['status'] == 'incomplete':
                row.update(status='invalid_page', mentions=[], relevance_reason=None,
                           reason=quality['reason'], llm_skipped=True)
            else:
                try:
                    local_pub = publication_day(page.get('published_date'), city)
                    request_data = {'url': page.get('canonical_url') or page['url'],
                        'title': page.get('title'), 'published_date': page.get('published_date'),
                        'source_text_kind': page['text_kind'], 'source_content_kind':quality['content_kind'],
                        'publication_day_local': local_pub.isoformat() if local_pub else None,
                        'collection_reference_date': page.get('reference_date'),
                        'city_timezone': CITIES[city]['timezone'], 'source_text': text}
                    provider_hash=digest(client.base.encode()) if isinstance(getattr(client,'base',None),str) else None
                    def request_hash(data):
                        return digest(json.dumps({'input':data,'prompt':prompt,'model':client.model,
                            'response_mode':response_mode,'provider_base_sha256':provider_hash},
                            sort_keys=True,ensure_ascii=False).encode())
                    request_fingerprint = request_hash(request_data)
                    legacy_body = re.split(r'(?m)^Comments\s*$',page['text'],maxsplit=1)[0]
                    legacy_body = '\n'.join(line for line in legacy_body.splitlines()
                        if not re.match(r'^\s*(?:PUBLICIDAD\s*$|Te puede interesar\s*:|Lee\s*:)',line,re.I))
                    reuse_context = {key:row.get(key) for key in ['text_sha256','published_date','canonical_url','model_requested']}
                    reuse_context.update(city=city,prompt_sha256=digest(prompt.encode()),response_mode=response_mode,
                        previous_request_fingerprint=request_hash(dict(request_data,source_text=legacy_body)))
                    row['request_fingerprint'] = request_fingerprint
                    response, reused_from = reusable_response(silver_root,page_id,request_fingerprint,
                        context=reuse_context,allow_rejected=revalidate_only) if not force else (None,None)
                    if response is None and revalidate_only:
                        row.update(response_reused=False,revalidation_unavailable=True)
                        raise ValueError('revalidation_response_unavailable')
                    if response is None:
                        response = generate_response(client,prompt,request_data,response_mode,out,page_id)
                    row.update(response_reused=bool(reused_from), reused_from=reused_from)
                    write_json(out / f'{page_id}.response.json', response)
                    row['response_sha256'] = digest((out / f'{page_id}.response.json').read_bytes())
                    row.update(model=response['model'], usage=response['usage'], response_id=response['response_id'])
                    row['finish_reason'] = response['finish_reason']
                    if response['finish_reason'] != 'stop':
                        raise IncompleteGeneration(response)
                    extracted = validate(json.loads(response['text']), text,
                                         published_date=page.get('published_date'),
                                          reference_date=page.get('reference_date'), city=city, text_is_plain=True,
                                          excluded_event_types=excluded_event_types)
                    row.update(extracted, model=response['model'], usage=response['usage'],
                               response_id=response['response_id'])
                except (LLMError, ValueError, TypeError, AttributeError) as exc:
                    row.update(status='error', mentions=[], reason=type(exc).__name__)
                    if isinstance(exc, ValueError):
                        row['validation_error'] = 'invalid_json' if isinstance(exc, json.JSONDecodeError) else str(exc)
                    if isinstance(exc, IncompleteGeneration):
                        response=exc.response
                        response_path=out / f'{page_id}.response.json'
                        if not response_path.exists():
                            write_json(response_path,response)
                        row.update(finish_reason=response.get('finish_reason'),usage=response.get('usage'),
                                   model=response.get('model'),response_id=response.get('response_id'),
                                   response_sha256=digest(response_path.read_bytes()),
                                   provider_code='content_filter' if response.get('finish_reason')=='content_filter' else None)
                    if isinstance(exc, LLMError):
                        row.update(error_message=str(exc), http_status=exc.status_code,
                                   provider_code=exc.provider_code)
                    if not row.get('usage'):
                        # Earlier chunks may already be billed even if a later one
                        # fails transport, filtering, or JSON parsing.
                        paid_responses=[json.loads(p.read_text()) for p in out.glob(f'{page_id}.chunk*.response.json')]
                        if paid_responses:
                            row['usage']={key:sum((r.get('usage') or {}).get(key,0) or 0 for r in paid_responses)
                                          for key in ['prompt_tokens','completion_tokens','total_tokens']}
            row['review_reasons'] = review_reasons(row,text,city, excluded_event_types=excluded_event_types)
            row['review_required'] = bool(row['review_reasons'])
            row['review_reason'] = row['review_reasons'][0] if row['review_reasons'] else None
            row['failure_kind'] = page_failure_kind(row)
            page_trace.outputs = {'source_quality':row.get('source_quality'), 'source_quality_reason':row.get('source_quality_reason'), 'source_content_kind':row.get('source_content_kind'), 'llm_skipped':row.get('llm_skipped',False), 'review_required':row['review_required'], 'review_reason':row.get('review_reason'), 'review_reasons':row['review_reasons'], 'calendar_items_hint':row.get('calendar_items_hint',0), 'failure_kind':row['failure_kind'], 'relevance_reason':row.get('relevance_reason'), 'status': row['status'], 'n_mentions': len(row['mentions']),
                                   'insufficient_evidence_reason':row.get('insufficient_evidence_reason'),
                                  'n_rejected': len(row.get('rejected_mentions', [])),
                                  'http_status': row.get('http_status'), 'provider_code': row.get('provider_code'),
                                  'validation_error': row.get('validation_error'), 'finish_reason':row.get('finish_reason'), 'response_reused': row.get('response_reused',False),
                                  'rejection_reasons': dict(Counter(reason for r in row.get('rejected_mentions',[]) for reason in r['reason_codes']))}
            if row['failure_kind'] not in {'none', 'validation_partial', 'source_incomplete', 'review_required'}:
                page_trace.error = (f"ProviderError http={row.get('http_status')} code={row.get('provider_code')}" if row['failure_kind']=='technical' and row.get('reason')=='LLMError' else 'ContentFilter' if row['failure_kind']=='content_filter' else row.get('validation_error') or row.get('reason') or 'ValidationRejected')
            row['trace_id'] = page_trace.id
        write_json(out / f'{page_id}.json', row)
        rows.append(row)
        with (out / 'events.jsonl').open('a',encoding='utf-8') as journal:
            journal.write(json.dumps({'at':datetime.now(UTC).isoformat(),'page_id':page_id,
                'comparison_id':comparison_id,'model_variant':model_variant, **page_trace.outputs},ensure_ascii=False)+'\n')
        print(f'{len(rows)}/{len(pages)}: {row["status"]}', flush=True)
        for rejected in row.get('rejected_mentions', []):
            print(f'  mention[{rejected["mention_index"]}]: ' + ', '.join(rejected['reason_codes']), flush=True)
        if row.get('validation_error'):
            print(f'  validation: {row["validation_error"]}', flush=True)
        if row.get('error_message'):
            print(row['error_message'], flush=True)
        if row.get('provider_code') == 'read_timeout':
            print(f'  Skipping page {page_id} after LLM read timeout.', flush=True)
        # Stop on provider failures that cannot be handled by skipping one article.
        if row.get('reason') == 'LLMError' and row.get('provider_code') not in {'content_filter', 'read_timeout'}:
            stopped_on_provider_failure = True
            break
    with (out / 'mentions.jsonl').open('x', encoding='utf-8') as f:
        for row in rows:
            for index, mention in enumerate(row['mentions']):
                f.write(json.dumps({'page_id': row['page_id'], 'mention_index': index,
                                    'url': row.get('canonical_url') or row['url'], 'bronze_url':row['url'],
                                    'published_date':row.get('published_date'),
                                    'published_date_source':row.get('published_date_source'), 'prompt_version': PROMPT_VERSION,
                                    'model': row['model'], 'city': city, 'comparison_id':comparison_id,'model_variant':model_variant, **mention}, ensure_ascii=False) + '\n')
    complete = len(rows) == len(pages) and all(r['status'] != 'error' and not r.get('rejected_mentions') and r.get('source_quality') != 'incomplete' and not r.get('review_required') for r in rows)
    outcome_counts = dict(Counter(r['status'] for r in rows))
    rejection_counts = dict(Counter(reason for r in rows for rejected in r.get('rejected_mentions',[]) for reason in rejected['reason_codes']))
    failure_counts = dict(Counter(page_failure_kind(r) for r in rows))
    failure_kind = ('technical' if failure_counts.get('technical') else
                    'content_filter' if failure_counts.get('content_filter') else
                    'source_incomplete' if failure_counts.get('source_incomplete') else
                    'review_required' if failure_counts.get('review_required') else
                    'none' if complete else 'validation_only')
    llm_usage = dict(Counter({key:sum((r.get('usage') or {}).get(key,0) or 0 for r in rows if not r.get('response_reused'))
                             for key in ['prompt_tokens','completion_tokens','total_tokens']}))
    extract_credits = sum(((record.get('response') or {}).get('usage') or {}).get('credits',0) or 0
                          for record in enrichment_records.values() if not record.get('cache_hit'))
    obs.run_summary(outcome_counts=outcome_counts, rejection_counts=rejection_counts,
                    failure_kind=failure_kind, page_failure_counts=failure_counts,
                    n_llm_skipped=sum(bool(r.get('llm_skipped')) for r in rows),
                    n_review_required=sum(bool(r.get('review_required')) for r in rows),
                    n_response_reused=sum(bool(r.get('response_reused')) for r in rows))
    write_json(out / 'manifest.json', {'taxonomy_version':TAXONOMY_VERSION,'comparison_id':comparison_id,'model_variant':model_variant,'city': city, 'status': 'complete' if complete else 'partial',
                                      'source_quality_version':SOURCE_QUALITY_VERSION,
                                      'source_quality_counts':dict(Counter(r.get('source_quality','unknown') for r in rows)),
                                      'source_quality_reason_counts':dict(Counter(r['source_quality_reason'] for r in rows if r.get('source_quality_reason'))),
                                      'n_llm_skipped':sum(bool(r.get('llm_skipped')) for r in rows),
                                      'n_review_required':sum(bool(r.get('review_required')) for r in rows),
                                      'failure_kind':failure_kind, 'page_failure_counts':failure_counts, 'new_llm_usage':llm_usage, 'tavily_extract_reported_credits':extract_credits,
                                      'n_enrichment_cache_hits':sum(bool(r.get('cache_hit')) for r in enrichment_records.values()),
                                      'outcome_counts':outcome_counts,'rejection_counts':rejection_counts,
                                      'silver_excluded_event_types': excluded_event_types,
                                      'excluded_event_type_counts': dict(sum((Counter(r.get('excluded_event_type_counts', {})) for r in rows), Counter())),
                                      'relevance_reason_counts':dict(Counter(r.get('relevance_reason') or 'unspecified' for r in rows if r['status']=='not_relevant')),
                                      'insufficient_evidence_reason_counts':dict(Counter(r.get('insufficient_evidence_reason') or 'unspecified' for r in rows if r['status']=='insufficient_evidence')),
                                      'n_response_reused':sum(bool(r.get('response_reused')) for r in rows),
                                      'bronze_run_id': bronze.name, 'n_pages_processed': len(rows),
                                      'n_pages_selected': len(pages), 'limit': limit,
                                      'force': force,
                                      'n_mentions': sum(len(r['mentions']) for r in rows),
                                      'n_rejected_mentions': sum(len(r.get('rejected_mentions', [])) for r in rows),
                                      'validation_version': VALIDATION_VERSION,
                                      'finished_at': datetime.now(UTC).isoformat()})
    print(f'Silver JSON: {out}')
    if stop_on_provider_failure and stopped_on_provider_failure:
        raise LLMError('Batch stopped after provider failure; partial Silver was saved.')
    return 0 if complete else 1
