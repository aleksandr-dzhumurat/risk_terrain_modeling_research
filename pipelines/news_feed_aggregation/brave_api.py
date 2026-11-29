"""Adapt Brave News Search to the Bronze search response format."""

import os
from datetime import date, timedelta

ENDPOINT = 'https://api.search.brave.com/res/v1/news/search'


def auth_headers():
    key = (os.environ.get('BRAVE_API_KEY', '').strip()
           or os.environ.get('brave_api_key', '').strip())
    if not key:
        raise ValueError('BRAVE_API_KEY is missing or empty. Set it in the environment or .env file.')
    return {'X-Subscription-Token': key, 'Accept': 'application/json'}


def search_params(query, config, window, max_results):
    # Bronze windows end on an exclusive local calendar day.
    last_day = date.fromisoformat(window['end_date']) - timedelta(days=1)
    params = {
        'q': query,
        'count': max_results,
        'freshness': f"{window['start_date']}to{last_day.isoformat()}",
        'country': 'MX' if config['city'] == 'mexico_city' else 'ALL',
        'safesearch': 'off',
        'spellcheck': 'false',
    }
    if config.get('language'):
        params['search_lang'] = config['language']
    elif config['city'] == 'belgrade':
        params['search_lang'] = 'sr'
    return params


def normalize_response(data):
    results = []
    for item in data['results']:
        profile = item.get('profile')
        results.append({
            **item,
            'content': item.get('description'),
            'source_name': profile.get('name') if isinstance(profile, dict) else None,
            'raw_content': None,
            # Brave's page_age can refer to a modification date.
            'published_date': None,
        })
    return {**data, 'results': results}
