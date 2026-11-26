"""Shared city profiles for every news pipeline stage."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CITIES = json.loads(Path(__file__).with_name('cities.json').read_text())


def layer_root(layer, city):
    if city not in CITIES:
        raise ValueError('Unknown city')
    return ROOT / 'data/news_feed_aggregation' / layer / city
