"""Minimal OpenAI-compatible chat client; credentials stay in memory."""

from __future__ import annotations
from .cities import CITIES, layer_root

import argparse
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from dotenv import load_dotenv

from . import observability as obs
from .errors import LLMError

ROOT = Path(__file__).resolve().parents[2]
MAX_REQUEST_ATTEMPTS = 3
RETRY_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


class LLMClient:
    def __init__(self, *, model=None, deployment=None, timeout=60):
        key = os.environ.get('OPENAI_API_KEY', '').strip()
        base = os.environ.get('OPENAI_API_BASE', 'https://api.openai.com/v1').strip().rstrip('/')
        if not key:
            raise LLMError('OPENAI_API_KEY is missing or empty')
        parts = urlsplit(base)
        if (parts.scheme != 'https' or not parts.netloc or parts.username or parts.password
                or parts.query or parts.fragment):
            raise LLMError('OPENAI_API_BASE must be an HTTPS API base without credentials or query parameters')
        path = parts.path.rstrip('/') or '/v1'
        if path.endswith(('/chat/completions', '/responses', '/models')):
            raise LLMError('OPENAI_API_BASE must point to the API base, not an individual endpoint')
        self.base = urlunsplit((parts.scheme, parts.netloc, path, '', ''))
        self.azure = bool(parts.hostname and parts.hostname.endswith(('.openai.azure.com', '.services.ai.azure.com')))
        configured_deployment = (os.environ.get('AZURE_OPENAI_LOW_RESORCE_DEPLOYMENT', '').strip()
                                 or os.environ.get('AZURE_OPENAI_DEPLOYMENT', '').strip())
        self.model = (deployment or model or configured_deployment
                      or os.environ.get('OPENAI_MODEL', '').strip() or 'openai/gpt-6.2-sol')
        using_deployment = bool(deployment or (not model and configured_deployment))
        if self.azure and self.model.startswith('openai/') and not using_deployment:
            self.model = self.model.removeprefix('openai/')
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(Authorization=f'Bearer {key}',
                                    **{'Content-Type': 'application/json'})

    def close(self):
        self.session.close()

    def _request(self, method, route, **kwargs):
        for attempt in range(1, MAX_REQUEST_ATTEMPTS + 1):
            try:
                return self._request_once(method, route, **kwargs)
            except LLMError as exc:
                retryable = (exc.status_code in RETRY_HTTP_STATUSES
                             or exc.provider_code in {'transport_error', 'read_timeout'})
                if (not retryable or exc.provider_code == 'content_filter'
                        or attempt == MAX_REQUEST_ATTEMPTS):
                    raise
                delay = 2 ** (attempt - 1)
                print(f'LLM temporary failure (HTTP {exc.status_code or "transport"}); '
                      f'retry {attempt + 1}/{MAX_REQUEST_ATTEMPTS} in {delay}s',
                      file=sys.stderr, flush=True)
                time.sleep(delay)

    def _request_once(self, method, route, **kwargs):
        try:
            response = self.session.request(method, self.base + route, timeout=(10, self.timeout),
                                            allow_redirects=False, **kwargs)
        except requests.ReadTimeout:
            raise LLMError('LLM transport failed (ReadTimeout)', provider_code='read_timeout') from None
        except requests.RequestException as exc:
            raise LLMError(f'LLM transport failed ({type(exc).__name__})',
                           provider_code='transport_error') from None
        if response.status_code != 200:
            try:
                error = response.json().get('error', {})
            except (ValueError, AttributeError):
                error = {}
            if isinstance(error, dict) and error.get('code') == 'DeploymentNotFound':
                raise LLMError('LLM HTTP 404 (DeploymentNotFound): the configured endpoint '
                               'could not resolve the model deployment', status_code=404,
                               provider_code='DeploymentNotFound')
            code = error.get('code') if isinstance(error, dict) else None
            code = code if isinstance(code, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', code) else None
            param = error.get('param') if isinstance(error, dict) else None
            param = param if isinstance(param, str) and re.fullmatch(r'[A-Za-z0-9_.\[\]-]{1,100}', param) else None
            message = error.get('message', '') if isinstance(error, dict) else ''
            # Extract fixed diagnostics only; never echo provider messages containing source text.
            hints = []
            if isinstance(message, str):
                if 'json' in message.lower():
                    hints.append('JSON mode: check response_format support and an explicit JSON instruction')
                if 'content' in message.lower() and ('filter' in message.lower() or 'policy' in message.lower()):
                    hints.append('Azure content filtering rejected this request')
                if 'unsupported' in message.lower() or 'not supported' in message.lower():
                    hints.append('A request parameter or model capability is unsupported')
                if 'context' in message.lower() and ('length' in message.lower() or 'maximum' in message.lower()):
                    hints.append('Request exceeds the model context limit')
            detail = f'code={code or "unknown"}' + (f', param={param}' if param else '')
            suffix = '; '.join(hints) or ('Temporary provider failure or rate limit'
                if response.status_code in RETRY_HTTP_STATUSES
                else 'Check provider request settings and deployment access')
            raise LLMError(f'LLM HTTP {response.status_code} ({detail}): {suffix}',
                           status_code=response.status_code, provider_code=code)
        try:
            body = response.json()
        except ValueError:
            raise LLMError('LLM returned invalid JSON') from None
        if not isinstance(body, dict) or body.get('error'):
            raise LLMError('LLM returned an error or an unexpected response')
        return body

    def models(self):
        body = self._request('GET', '/models')
        rows = body.get('data')
        if not isinstance(rows, list):
            raise LLMError('Model listing has an unexpected format')
        return [r['id'] for r in rows if isinstance(r, dict) and isinstance(r.get('id'), str)]

    def chat(self, messages, *, json_object=False, response_schema=None):
        metadata = {'ls_provider': 'azure' if self.azure else 'openai',
                    'ls_model_name': self.model, 'deployment': self.model}
        inputs = {'messages': messages} if obs.log_content() else {'message_count': len(messages)}
        with obs.span('chat.completions', run_type='llm', inputs=inputs, metadata=metadata) as trace:
            try:
                result = self._chat(messages, json_object=json_object, response_schema=response_schema)
            except LLMError as exc:
                trace.outputs = {'http_status': exc.status_code, 'provider_code': exc.provider_code}
                trace.error = f'LLMError http={exc.status_code} code={exc.provider_code or "unknown"}'
                raise
            trace.update(ls_model_name=result['model'])
            trace.outputs = {'usage_metadata': obs.usage_metadata(result.get('usage'), result['model']),
                             'model': result['model'], 'finish_reason': result['finish_reason']}
            if result['finish_reason'] != 'stop':
                trace.error = 'Generation stopped: ' + str(result['finish_reason'])
            if obs.log_content():
                trace.outputs['choices'] = [{'message': {'role': 'assistant', 'content': result['text']}}]
            result['trace_id'] = trace.id
            return result

    def _chat(self, messages, *, json_object=False, response_schema=None):
        if not self.model:
            raise LLMError('Set OPENAI_MODEL or pass --model (see --list-models)')
        payload = {'model': self.model, 'messages': messages, 'stream': False}
        if response_schema is not None:
            payload['response_format'] = {'type':'json_schema','json_schema': {
                'name':'urban_news_mentions','strict':True,'schema':response_schema}}
        elif json_object:
            payload['response_format'] = {'type': 'json_object'}
        body = self._request('POST', '/chat/completions', json=payload)
        try:
            choice = body['choices'][0]
            message = choice['message']
            content = message['content']
        except (KeyError, IndexError, TypeError):
            raise LLMError('Chat response has no message') from None
        finish_reason = 'refusal' if message.get('refusal') else choice.get('finish_reason')
        if not isinstance(content,str) or not content.strip():
            if finish_reason in {'content_filter','length','refusal'}:
                content = ''
            else:
                raise LLMError('LLM returned an empty message')
        return {'text': content, 'model': body.get('model', self.model),
                'response_id': body.get('id'), 'usage': body.get('usage'),
                'finish_reason': finish_reason}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--model')
    parser.add_argument('--deployment', help='Azure deployment name; overrides the model setting')
    parser.add_argument('--list-models', action='store_true', help='List provider model IDs without generating text')
    parser.add_argument('--test', action='store_true', help='Only test connectivity with an OK request')
    parser.add_argument('--comparison-id', help='Shared comparison label for both model runs')
    parser.add_argument('--model-variant', help='Variant label; defaults to deployment when comparison-id is set')
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--bronze-root', type=Path)
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument('--bronze-run', type=Path, help='Process one pinned Bronze directory')
    source_group.add_argument('--bronze-batch-manifest', type=Path, help='Process exactly the pinned Bronze batch')
    source_group.add_argument('--all-bronze', action='store_true', help='Process all deduplicated complete Bronze runs')
    source_group.add_argument('--latest-postgres', action='store_true',
                              help='Process the latest complete Bronze run from Postgres using its stored publications')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--revalidate-only', action='store_true', help='Revalidate cached responses only; no Tavily or LLM requests')
    parser.add_argument('--no-enrich-pages', action='store_true', help='Skip the default Tavily Extract step for snippet-only articles')
    parser.add_argument('--response-mode', choices=['json_schema','json_object'], default='json_schema')
    parser.add_argument('--limit', type=int, help='Maximum unique URLs to process')
    parser.add_argument('--force', action='store_true',
                        help='Reprocess Bronze into a new Silver run even if a matching complete run exists')
    args = parser.parse_args(argv)
    if args.latest_postgres and (args.bronze_root or args.test or args.list_models):
        parser.error('--latest-postgres requires Silver extraction without --bronze-root')
    if args.revalidate_only and (args.force or args.test or args.list_models):
        parser.error('--revalidate-only cannot be combined with --force, --test or --list-models')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    load_dotenv(args.env_file, override=False)
    args.comparison_id = args.comparison_id or os.environ.get('NEWS_COMPARISON_ID')
    args.model_variant = args.model_variant or os.environ.get('NEWS_MODEL_VARIANT')
    for value in [args.comparison_id,args.model_variant]:
        if value is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}',value):
            parser.error('Comparison labels must be 1..128 characters: letters, digits, _ . : / -')
    if args.model_variant and not args.comparison_id:
        parser.error('--model-variant requires --comparison-id (or NEWS_COMPARISON_ID)')
    client = None
    try:
        obs.configure()
        client = LLMClient(model=args.model, deployment=args.deployment)
        if args.comparison_id and not args.model_variant:
            args.model_variant = client.model
        if args.list_models:
            for model in client.models():
                print(model)
            return 0
        if not args.test:
            from .silver_batch import extract_single
            if args.latest_postgres:
                from .postgres import load_latest_bronze
                snapshot = load_latest_bronze(args.city)
                return extract_single(client, None, args.out or layer_root('silver', args.city),
                                      city=args.city, bronze_snapshot=snapshot, limit=args.limit,
                                      force=args.force, response_mode=args.response_mode,
                                      revalidate_only=args.revalidate_only, comparison_id=args.comparison_id,
                                      model_variant=args.model_variant)
            if args.all_bronze or args.bronze_batch_manifest:
                from .silver_batch import extract_all
                return extract_all(client, args.bronze_root or layer_root('bronze', args.city),
                                   args.out or layer_root('silver', args.city), city=args.city,
                                   bronze_batch_manifest=args.bronze_batch_manifest, limit=args.limit, force=args.force, enrich_pages=not args.no_enrich_pages, response_mode=args.response_mode, revalidate_only=args.revalidate_only, comparison_id=args.comparison_id, model_variant=args.model_variant)
            return extract_single(client, args.bronze_root or layer_root('bronze', args.city), args.out or layer_root('silver', args.city), limit=args.limit, force=args.force, city=args.city, bronze_run=args.bronze_run, enrich_pages=not args.no_enrich_pages, response_mode=args.response_mode, revalidate_only=args.revalidate_only, comparison_id=args.comparison_id, model_variant=args.model_variant)
        result = client.chat([{'role': 'user', 'content': 'Reply with exactly OK. Do not add any other text.'}])
        print(f'Model: {result["model"]}')
        print(f'Reply: {result["text"]}')
        print(f'Usage: {result["usage"]}')
        return 0 if result['text'].strip() == 'OK' else 1
    except LLMError as exc:
        parser.exit(1, f'{exc}\n')
    except ValueError as exc:
        parser.exit(1, f'{exc}\n')
    except (KeyError, OSError) as exc:
        parser.exit(1, f'Local pipeline failed ({type(exc).__name__}); check Bronze and output files.\n')
    finally:
        if client is not None:
            client.close()
        obs.flush()


if __name__ == '__main__':
    raise SystemExit(main())
