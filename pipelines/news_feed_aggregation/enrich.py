"""Recover article text through Tavily Extract; never mutate search Bronze."""
import hashlib
import ipaddress
import json
import os
import uuid
from datetime import UTC, datetime
from urllib.parse import urlsplit, parse_qs

import requests

from .collect import write_json
from .errors import LLMError

VERSION = 'tavily_extract_v1'
DATE_POLICY_VERSION = 'preserve_search_date_v1'


def public_url(url):
    if not isinstance(url,str):
        return False
    try:
        parts=urlsplit(url)
        host=parts.hostname or ''
        if parts.scheme != 'https' or parts.username or parts.password or parts.port not in (None,443):
            return False
        if '.' not in host or host.endswith(('.local','.localhost','.internal')):
            return False
        try:
            return ipaddress.ip_address(host).is_global
        except ValueError:
            return True
    except ValueError:
        return False


def canonical_url(url):
    """Resolve only known Google redirect endpoints locally, with redirects disabled.

    Publisher URLs are fetched by Tavily, not by a local arbitrary-URL HTTP client.
    """
    if not public_url(url):
        return None
    parts=urlsplit(url)
    if parts.hostname not in {'google.com','www.google.com'}:
        return url
    if parts.path != '/url':
        return None
    query=parse_qs(parts.query)
    for key in ['url','q']:
        candidate=query.get(key,[''])[0]
        if public_url(candidate) and urlsplit(candidate).hostname not in {'google.com','www.google.com'}:
            return candidate
    # No API authorization headers on the redirect request.
    try:
        with requests.get(url,timeout=(10,20),allow_redirects=False,stream=True) as response:
            target=response.headers.get('Location')
            if response.status_code in {301,302,303,307,308} and public_url(target):
                if urlsplit(target).hostname not in {'google.com','www.google.com'}:
                    return target
    except requests.RequestException:
        pass
    return None


def enrich_page(page, cache_root, *, offline=False):
    identity={'version':VERSION,'url':page['url'],
              'source_text_sha256':hashlib.sha256(page['text'].encode()).hexdigest()}
    cache_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder=cache_root/cache_key
    for path in sorted(folder.glob('*.json'), reverse=True):
        prior=json.loads(path.read_text())
        if prior.get('status')=='ok' and prior.get('input')==identity:
            return apply_enrichment(page,prior),dict(prior, cache_hit=True)
    if offline:
        return dict(page), {'input':identity,'status':'not_cached','cache_hit':False,'error':'offline_cache_miss'}
    key=os.environ.get('TAVILY_API_KEY','').strip()
    if not key:
        raise ValueError('TAVILY_API_KEY is required for page enrichment; use --no-enrich-pages to disable it')
    record={'input':identity,'fetched_at':datetime.now(UTC).isoformat()}
    with requests.Session() as session:
        target=canonical_url(page['url'])
        record['canonical_url']=target
        if target is None:
            record.update(status='unresolved_url',error='no_safe_publisher_url')
        else:
            try:
                response=session.post('https://api.tavily.com/extract',
                    headers={'Authorization':f'Bearer {key}'},json={'urls':[target],
                        'extract_depth':'basic','format':'markdown','include_published_date':True,'include_usage':True},
                    timeout=(10,60),allow_redirects=False)
            except requests.RequestException:
                record.update(status='error',error='extract_transport_error')
            else:
                record['http_status']=response.status_code
                if response.status_code != 200:
                    record.update(status='error',error='extract_http_error')
                else:
                    try:
                        data=response.json()
                    except ValueError:
                        data={}
                    # Preserve provider response for provenance, including failed_results.
                    record['response']=data
                    results=data.get('results',[]) if isinstance(data,dict) else []
                    usable=[r for r in results if isinstance(r,dict) and r.get('url')==target
                            and isinstance(r.get('raw_content'),str) and r['raw_content'].strip()]
                    record.update(status='ok' if len(usable)==1 else 'error')
                    if usable:
                        record['article']=usable[0]
                    else:
                        record['error']='extract_no_article'
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/(datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]+'.json'),record)
    if record.get('http_status') in {401,403,429,432,433}:
        raise LLMError('Tavily Extract access/quota failure',status_code=record['http_status'],provider_code='tavily_extract')
    return apply_enrichment(page,record),dict(record, cache_hit=False)


def apply_enrichment(page,record):
    result=dict(page)
    result['publication_date_policy'] = DATE_POLICY_VERSION
    if record['status']=='ok':
        article=record['article']
        result.update(text=article['raw_content'],text_kind='tavily_extract',
                      canonical_url=record['canonical_url'])
        # Extract may report a fetch-time fallback rather than the publisher's date.
        # Keep the raw value for audit, but never use it as a date reference.
        result['extract_published_date_raw'] = article.get('published_date')
        result['extract_published_date_trusted'] = False
    return result
