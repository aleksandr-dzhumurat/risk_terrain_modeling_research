"""Opt-in LangSmith traces for the HTTP client and local Silver pipeline."""

import os
import json
import math
import sys
import warnings
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_parent = ContextVar('news_trace_parent', default=None)
_summary = ContextVar('news_trace_summary', default=None)
_labels = ContextVar('news_comparison_labels', default=None)
_client = None
TRUTHY = {'1', 'true', 'yes', 'on'}


def enabled():
    return os.getenv('LANGSMITH_TRACING', '').strip().lower() in TRUTHY


def log_content():
    return os.getenv('LANGSMITH_LOG_CONTENT', '').strip().lower() in TRUTHY


def configure():
    """Fail before paid LLM calls if explicitly requested tracing is misconfigured."""
    global _client
    if not enabled():
        return
    if not os.getenv('LANGSMITH_API_KEY', '').strip():
        raise ValueError('LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY is missing')
    if _client is None:
        try:
            from langsmith import Client
        except ImportError:
            raise ValueError('Install tracing dependencies: uv sync --extra observability') from None
        _client = Client()


class Span:
    def __init__(self, tree=None):
        self.tree = tree
        self.outputs = {}
        self.error = None

    @property
    def id(self):
        return str(self.tree.id) if self.tree else None

    def update(self, **metadata):
        if self.tree:
            self.tree.add_metadata(metadata)


@contextmanager
def comparison_context(comparison_id=None, model_variant=None):
    labels = dict(_labels.get() or {})
    if comparison_id is not None:
        labels['comparison_id'] = comparison_id
    if model_variant is not None:
        labels['model_variant'] = model_variant
    token = _labels.set(labels)
    try:
        yield
    finally:
        _labels.reset(token)


@contextmanager
def span(name, *, run_type='chain', inputs=None, metadata=None):
    if not enabled():
        yield Span()
        return
    configure()
    from langsmith.run_trees import RunTree
    tree = None
    try:
        labels = _labels.get() or {}
        tree = RunTree(name=name, run_type=run_type, inputs=inputs or {},
                       parent_run=_parent.get(), client=_client,
                       tags=[f'{key}:{value}' for key,value in sorted(labels.items())],
                       project_name=os.getenv('LANGSMITH_PROJECT', 'crime-news'),
                       extra={'metadata': {'entrypoint': os.path.basename(sys.argv[0]),
                                           'pipeline': 'news_feed_aggregation', **(metadata or {}), **labels}})
        tree.post()
    except Exception:
        warnings.warn('LangSmith trace creation failed; local pipeline will continue.', RuntimeWarning)
        tree = None
    state = Span(tree)
    token = _parent.set(tree)
    try:
        yield state
    except BaseException as exc:
        from .errors import LLMError
        if isinstance(exc, LLMError):
            state.outputs.update(http_status=exc.status_code, provider_code=exc.provider_code)
            state.error = state.error or f'LLMError http={exc.status_code} code={exc.provider_code or "unknown"}'
        state.error = state.error or type(exc).__name__  # retain explicitly sanitized diagnostics
        raise
    finally:
        _parent.reset(token)
        if tree:
            try:
                tree.end(outputs=state.outputs, error=state.error)
                tree.patch()
            except Exception:
                warnings.warn('LangSmith trace update failed; local results are retained.', RuntimeWarning)


def annotate(**metadata):
    tree = _parent.get()
    if tree:
        tree.add_metadata(metadata)


def current_id():
    tree = _parent.get()
    return str(tree.id) if tree else None


def run_summary(**values):
    """Attach sanitized outcome counts to the current chain."""
    tree = _parent.get()
    if tree:
        tree.add_metadata(values)
    summary = _summary.get()
    if summary is not None:
        summary.update(values)


def observe(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with comparison_context(kwargs.get('comparison_id'),kwargs.get('model_variant')):
                with span(name) as state:
                    summary = {}
                    token = _summary.set(summary)
                    try:
                        result = fn(*args, **kwargs)
                        if isinstance(result, int):
                            state.outputs = {'exit_code': result, **summary}
                            if result and summary.get('failure_kind') != 'validation_only':
                                state.error = 'Pipeline returned a partial/error result: ' + str(summary.get('failure_kind') or 'unknown')
                        elif isinstance(result, dict):
                            state.outputs = {key: result[key] for key in ['status','validation_status','validation_version'] if key in result}
                            if isinstance(result.get('rejected_mentions'),list):
                                from collections import Counter
                                state.outputs['rejection_counts'] = dict(Counter(reason for r in result['rejected_mentions'] for reason in r['reason_codes']))
                        return result
                    finally:
                        _summary.reset(token)
        return wrapped
    return decorate


def flush():
    if _client is not None:
        try:
            _client.flush()
        except Exception:
            warnings.warn('LangSmith flush failed; inspect local results and tracing service.', RuntimeWarning)


def usage_metadata(usage, model=None):
    """Azure/OpenAI usage → LangSmith token accounting, not guessed dollar prices."""
    if not isinstance(usage, dict):
        return {}
    mapped = {}
    for source, dest in [('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens'),
                         ('total_tokens', 'total_tokens')]:
        value = usage.get(source)
        if type(value) is int and value >= 0:
            mapped[dest] = value
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if type(cached) is int and cached >= 0:
        mapped['input_token_details'] = {'cache_read': cached}
    prices_file = os.getenv('LANGSMITH_MODEL_PRICES_FILE', '').strip()
    if prices_file and model:
        try:
            prices = json.loads(Path(prices_file).read_text())[model]
            def rate(name):
                value = prices[name]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid price')
                return value / 1_000_000
            tokens_in, tokens_out = mapped['input_tokens'], mapped['output_tokens']
            cached_count = min(cached or 0, tokens_in)
            normal_rate = rate('input_per_million')
            cache_rate = rate('cached_input_per_million') if 'cached_input_per_million' in prices else normal_rate
            mapped['input_cost'] = (tokens_in - cached_count) * normal_rate + cached_count * cache_rate
            mapped['output_cost'] = tokens_out * rate('output_per_million')
            mapped['total_cost'] = mapped['input_cost'] + mapped['output_cost']
        except (OSError, ValueError, KeyError, TypeError):
            warnings.warn('No valid explicit model price; reporting tokens without custom cost.', RuntimeWarning)
    return mapped
