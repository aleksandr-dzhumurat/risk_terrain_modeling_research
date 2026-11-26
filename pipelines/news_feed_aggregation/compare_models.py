"""Compare local Silver model variants on identical inference inputs; no API calls."""
import argparse
import hashlib
from collections import Counter
from datetime import UTC, datetime
from difflib import SequenceMatcher
import json
import os
import re
from pathlib import Path
import unicodedata
from urllib.parse import urlencode, urlsplit
import uuid

from dotenv import load_dotenv
from .cities import ROOT, CITIES, layer_root
from .taxonomy import canonical_event_type

FIELDS = ('event_type','event_date','event_year','event_month','event_day','date_precision','started_at','ongoing','place_text')


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC',value).casefold().split()) if isinstance(value,str) else value


def features(mention):
    result = {key:norm(mention.get(key)) for key in FIELDS}
    result['event_type'] = canonical_event_type(result['event_type'])
    # Historical full-date responses did not carry explicit components.
    if isinstance(result['event_date'], str):
        try:
            day = datetime.fromisoformat(result['event_date']).date()
            result.update(event_year=day.year, event_month=day.month, event_day=day.day, date_precision='day')
        except ValueError:
            pass
    value = mention.get('started_at')
    if isinstance(value,str):
        try:
            timestamp=datetime.fromisoformat(value.replace('Z','+00:00'))
            if timestamp.tzinfo:
                result['started_at']=timestamp.astimezone(UTC).isoformat()
        except ValueError:
            pass
    return result


def mentions(page):
    result=[]
    for index,mention in enumerate(page.get('mentions',[])):
        result.append({'features':features(mention),'validation':'accepted','reasons':[],
                       'index':mention.get('source_mention_index',index),'mention':mention})
    for rejected in page.get('rejected_mentions',[]):
        mention=rejected.get('mention')
        if isinstance(mention,dict):
            result.append({'features':features(mention),'validation':'rejected',
                           'reasons':sorted(rejected.get('reason_codes',[])),
                           'index':rejected.get('mention_index'),'mention':mention})
    return result


def signature(item):
    return json.dumps(item['features'],sort_keys=True,ensure_ascii=False)


def pair_score(left,right):
    a,b=left['features'],right['features']
    exact=lambda key: a[key] is not None and a[key]==b[key]
    place=SequenceMatcher(None,a['place_text'],b['place_text']).ratio() if isinstance(a['place_text'],str) and isinstance(b['place_text'],str) and a['place_text'] and b['place_text'] else 0
    anchors=int(exact('event_type'))+int(exact('event_date'))+int(bool(a['place_text'] and b['place_text'] and place>=.8))
    return 3*int(exact('event_type'))+3*int(exact('event_date'))+4*place if anchors>=2 else None


def differences(left_page,right_page):
    left,right=mentions(left_page),mentions(right_page)
    pairs=[]
    # Align exact feature multisets first; mention order and quote wording are ignored.
    for a in list(left):
        candidates=[b for b in right if signature(a)==signature(b)]
        if candidates:
            b=next((b for b in candidates if b['validation']==a['validation']),candidates[0])
            left.remove(a);right.remove(b);pairs.append((a,b))
    # Pair only mutually unique best candidates, never silently break ambiguous ties.
    while left and right:
        scores={(i,j):pair_score(a,b) for i,a in enumerate(left) for j,b in enumerate(right)}
        scores={key:value for key,value in scores.items() if value is not None}
        options=[]
        for (i,j),score in scores.items():
            row=[v for (x,y),v in scores.items() if x==i]
            col=[v for (x,y),v in scores.items() if y==j]
            if score==max(row)==max(col) and row.count(score)==col.count(score)==1:
                options.append((score,i,j))
        if not options:
            break
        _,i,j=max(options)
        pairs.append((left.pop(i),right.pop(j)))
    changes=[]
    for a,b in pairs:
        changed=[key for key in FIELDS if a['features'][key]!=b['features'][key]]
        validation=a['validation']!=b['validation']
        if changed or validation:
            changes.append({'kind':'feature_difference' if changed else 'validation_difference',
                            'changed_fields':changed,'left':a,'right':b})
    for side,remaining in [('left',left),('right',right)]:
        for item in remaining:
            changes.append({'kind':f'only_{side}','changed_fields':[],side:item,
                            'note':'Unpaired mention; event identity is not established.'})
    return changes


def select_runs(root,model=None,explicit=None,city='mexico_city',comparison_id=None,variant=None):
    selected={}
    for path in ([Path(p) for p in explicit] if explicit else sorted(root.glob('*'))):
        if not path.is_dir() or not (path/'run.json').is_file() or not (path/'manifest.json').is_file():
            if explicit:
                raise ValueError(f'Not a finalized Silver directory: {path}')
            continue
        config=json.loads((path/'run.json').read_text())
        manifest=json.loads((path/'manifest.json').read_text())
        if manifest.get('status') not in {'complete','partial'}:
            continue
        if config.get('city',city)!=city:
            if explicit:
                raise ValueError('Explicit Silver run belongs to another city')
            continue
        if model and config.get('model_requested')!=model:
            continue
        if comparison_id and config.get('comparison_id')!=comparison_id:
            continue
        if variant and config.get('model_variant')!=variant:
            continue
        bronze=config.get('bronze_run_id') or manifest.get('bronze_run_id')
        if not bronze:
            raise ValueError('Silver run has no pinned Bronze ID')
        timestamp=datetime.fromisoformat(manifest['finished_at'].replace('Z','+00:00'))
        if timestamp.tzinfo is None:
            raise ValueError('Silver finished_at requires a timezone')
        entry=(timestamp,path.name,path.resolve(),config)
        if bronze not in selected or entry[:2]>selected[bronze][:2]:
            selected[bronze]=entry
    if len({value[3].get('model_requested') for value in selected.values()})>1:
        raise ValueError('Each side must contain one requested model/deployment')
    return {key:(value[2],value[3]) for key,value in selected.items()}


def pages(path):
    result={}
    for file in sorted(path.glob('*.json')):
        if file.name in {'run.json','manifest.json'} or '.response.' in file.name or '.enrichment.' in file.name:
            continue
        row=json.loads(file.read_text())
        if isinstance(row,dict) and isinstance(row.get('page_id'),str):
            result[row['page_id']]=row
    return result


def inference_origin(path,page):
    """Revalidated rows may describe new plain text while their model saw old Markdown."""
    visited=set()
    while page.get('response_reused'):
        marker=(str(path),page['page_id'])
        if marker in visited or len(visited)>=50:
            raise ValueError('Invalid cached-response lineage')
        visited.add(marker)
        source=page.get('reused_from')
        if not source:
            raise ValueError('Missing cached-response provenance')
        path=Path(source)
        page=json.loads((path/(page['page_id']+'.json')).read_text())
    return path,page,json.loads((path/'run.json').read_text())


def incompatibilities(left_run,left,right_run,right):
    result=[]
    _,a,ac=inference_origin(left_run,left)
    _,b,bc=inference_origin(right_run,right)
    for key in ['llm_input_text_sha256','published_date','canonical_url','text_kind','url']:
        if key=='llm_input_text_sha256' and (not a.get(key) or not b.get(key)):
            result.append('missing_inference_input_hash')
        elif a.get(key)!=b.get(key):
            result.append('different_inference_'+key)
    for key in ['prompt_sha256','response_mode','input_sha256']:
        if not ac.get(key) or not bc.get(key):
            result.append('missing_'+key)
        elif ac[key]!=bc[key]:
            result.append('different_'+key)
    if left.get('validation_version')!=right.get('validation_version') or not left.get('validation_version'):
        result.append('different_or_missing_validation_version')
    if left.get('llm_input_text_sha256')!=right.get('llm_input_text_sha256'):
        result.append('different_validation_input')
    return result


def technical_failure(page):
    return bool(page.get('reason') not in {None,'no_source_text'} or page.get('finish_reason') not in {None,'stop'})


def trace_url(project_url,run_config,page):
    if not project_url or not run_config.get('trace_id'):
        return None
    return project_url.rstrip('/')+'?'+urlencode({'peek':page.get('trace_id') or run_config['trace_id'],
        'peeked_trace':run_config['trace_id'],'peek_project':urlsplit(project_url).path.rstrip('/').split('/')[-1]})


def compare(left_runs,right_runs,project_url=None):
    cases,excluded=[],[]
    counts=Counter({'comparable_pages':0,'identical_pages':0,'disagreement_pages':0})
    for bronze in sorted(set(left_runs)|set(right_runs)):
        if bronze not in left_runs or bronze not in right_runs:
            excluded.append({'bronze_run_id':bronze,'reason':'missing_variant_for_bronze'})
            continue
        lp,lc=left_runs[bronze];rp,rc=right_runs[bronze]
        a,b=pages(lp),pages(rp)
        for page_id in sorted(set(a)|set(b)):
            common={'bronze_run_id':bronze,'page_id':page_id,'left_run':str(lp),'right_run':str(rp)}
            if page_id not in a or page_id not in b:
                excluded.append(dict(common,reason='page_not_processed_in_both_variants'))
                continue
            left,right=a[page_id],b[page_id]
            if technical_failure(left) or technical_failure(right):
                excluded.append(dict(common,reason='technical_failure',
                    left_error={k:left.get(k) for k in ['reason','provider_code','finish_reason','validation_error']},
                    right_error={k:right.get(k) for k in ['reason','provider_code','finish_reason','validation_error']}))
                continue
            mismatch=incompatibilities(lp,left,rp,right)
            if mismatch:
                excluded.append(dict(common,reason='incompatible_inputs',details=mismatch))
                continue
            counts['comparable_pages']+=1
            changes=differences(left,right)
            if not changes:
                counts['identical_pages']+=1
                continue
            counts['disagreement_pages']+=1
            counts.update(change['kind'] for change in changes)
            cases.append(dict(common,url=left.get('canonical_url') or left['url'],changes=changes,
                left_model=lc.get('model_requested'),right_model=rc.get('model_requested'),
                left_actual_model=left.get('model'),right_actual_model=right.get('model'),
                left_trace=trace_url(project_url,lc,left),right_trace=trace_url(project_url,rc,right),
                source_excerpt=(lp/(page_id+'.source.txt')).read_text()[:1500] if (lp/(page_id+'.source.txt')).is_file() else None,
                left_source_file=str(lp/(page_id+'.source.txt')),
                right_source_file=str(rp/(page_id+'.source.txt'))))
    return cases,excluded,dict(counts)


def report_markdown(cases,summary):
    lines=['# Silver model comparison','', 'Only comparable pages with disagreements are listed.',
           'Quote wording and mention order are ignored. Unpaired mentions do not establish event identity.',
           '', '```json',json.dumps(summary,ensure_ascii=False,indent=2),'```','']
    for index,case in enumerate(cases,1):
        lines += [f'## {index}. {case["page_id"]}', '',f'Source: {case["url"]}',
                  f'Bronze: {case["bronze_run_id"]}',f'Left: {case["left_model"]} — {case["left_run"]}',
                  f'Right: {case["right_model"]} — {case["right_run"]}',
                  f'Left trace: {case.get("left_trace") or "project URL not configured"}',
                  f'Right trace: {case.get("right_trace") or "project URL not configured"}',
                  f'Full left source: {case["left_source_file"]}',
                  f'Full right source: {case["right_source_file"]}','']
        if case.get('source_excerpt'):
            lines += ['Source excerpt:', '']+['    '+line for line in case['source_excerpt'].splitlines()]+['']
        for change in case['changes']:
            lines += ['```json',json.dumps(change,ensure_ascii=False,indent=2),'```','']
    return '\n'.join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city',choices=CITIES,default='mexico_city')
    parser.add_argument('--silver-root',type=Path)
    parser.add_argument('--comparison-id', help='Restrict both sides to this comparison label')
    for side in ['left','right']:
        group=parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f'--{side}-model',help='Exact model_requested / Azure deployment name')
        group.add_argument(f'--{side}-variant',help='Exact model_variant label; use with --comparison-id')
        group.add_argument(f'--{side}-run',type=Path,action='append',help='Pin a Silver directory; repeatable')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--langsmith-project-url')
    parser.add_argument('--env-file',type=Path,default=ROOT/'.env')
    args=parser.parse_args(argv)
    if (args.left_variant or args.right_variant) and not args.comparison_id:
        parser.error('--left-variant/--right-variant require --comparison-id')
    load_dotenv(args.env_file,override=False)
    project=args.langsmith_project_url or os.environ.get('LANGSMITH_PROJECT_URL')
    if project:
        parsed=urlsplit(project)
        if parsed.scheme!='https' or parsed.hostname not in {'smith.langchain.com','eu.smith.langchain.com','apac.smith.langchain.com'} or parsed.query or parsed.fragment or not re.fullmatch(r'/o/[\w-]+/projects/p/[\w-]+/?',parsed.path):
            parser.error('Use a clean HTTPS LangSmith project URL without query/fragment')
    try:
        root=args.silver_root or layer_root('silver',args.city)
        left=select_runs(root,args.left_model,args.left_run,args.city,args.comparison_id,args.left_variant)
        right=select_runs(root,args.right_model,args.right_run,args.city,args.comparison_id,args.right_variant)
        if not left or not right:
            raise ValueError('No finalized Silver runs for one of the variants; check deployment names')
        cases,excluded,counts=compare(left,right,project)
        summary={'city':args.city,'comparison_id':args.comparison_id,'left_variant':args.left_variant,
                 'right_variant':args.right_variant,'left_runs':len(left),'right_runs':len(right),**counts,
                 'comparison_valid':counts['comparable_pages']>0,
                 'excluded_cases':len(excluded),'exclusion_reasons':dict(Counter(c['reason'] for c in excluded))}
        out=args.out or ROOT/'data/news_feed_aggregation/reports/model_comparisons'/args.city/(datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8])
        out.mkdir(parents=True,exist_ok=False)
        for name,rows in [('disagreements.jsonl',cases),('excluded.jsonl',excluded)]:
            (out/name).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        selections={side:[{'bronze_run_id':bronze,'path':str(path),'model_requested':config.get('model_requested'),
                          'comparison_id':config.get('comparison_id'),'model_variant':config.get('model_variant'),
                          'run_config_sha256':hashlib.sha256((path/'run.json').read_bytes()).hexdigest(),
                          'manifest_sha256':hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()}
                         for bronze,(path,config) in sorted(selected.items())]
                    for side,selected in [('left',left),('right',right)]}
        (out/'comparison.json').write_text(json.dumps({'city':args.city,'features':FIELDS,'selections':selections,
            'ignored':['quote wording','mention order','empty not_relevant vs insufficient_evidence','reason-only differences when both mentions rejected'],
            'event_alignment':'exact features first; then mutually unique best candidates with >=2 matching anchors'},
            ensure_ascii=False,indent=2),encoding='utf-8')
        (out/'report.md').write_text(report_markdown(cases,summary),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False))
        print(f'Report: {out / "report.md"}')
        if not counts['comparable_pages']:
            print('No comparable pages: inspect excluded.jsonl; this is not evidence that models agree.')
            return 2
        return 0
    except (ValueError,OSError,KeyError,TypeError) as exc:
        parser.exit(1,f'Comparison failed ({type(exc).__name__}): check run metadata, cached-response lineage and a new output path.\n')


if __name__=='__main__':
    raise SystemExit(main())
