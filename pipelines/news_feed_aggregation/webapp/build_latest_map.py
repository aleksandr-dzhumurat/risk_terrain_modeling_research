"""Build the simplified Mexico City atlas from the latest complete Gold batch."""

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import webbrowser

from ..cities import ROOT
from .build_news_interactive import DEFAULT_DISTRICTS, DEFAULT_TRANSLATIONS, build

CITY = 'mexico_city'
DATA = ROOT / 'data' / 'news_feed_aggregation'
DEFAULT_BASEMAP = DATA / 'maps' / 'basemaps' / 'geofabrik_interactive_cdmx_v2.json'


def latest_gold_batch(directory):
    """Select by chronological run ID, independent of filesystem timestamps."""
    for path in sorted(directory.glob('*/manifest.json'), reverse=True):
        manifest = json.loads(path.read_text())
        if (manifest.get('layer') == 'gold_batch' and manifest.get('city') == CITY
                and manifest.get('status') == 'complete'):
            return path
    raise ValueError(f'No complete {CITY} Gold batch manifest found in {directory}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basemap', type=Path, default=DEFAULT_BASEMAP)
    parser.add_argument('--districts', type=Path, default=DEFAULT_DISTRICTS, help='Local Mexico City district boundaries JSON')
    parser.add_argument('--out', type=Path, help='New directory for the map and summary')
    descriptions = parser.add_mutually_exclusive_group()
    descriptions.add_argument(
        '--translations', type=Path, default=DEFAULT_TRANSLATIONS,
        help='JSON file with reviewed English descriptions',
    )
    descriptions.add_argument('--source-quotes', action='store_true', help='Use original quotes instead of English descriptions')
    parser.add_argument('--open', action='store_true', help='Open the generated HTML in your default browser')
    args = parser.parse_args(argv)

    try:
        manifest = latest_gold_batch(DATA / 'gold_batches' / CITY)
        stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
        output = args.out or DATA / 'maps' / CITY / f'{manifest.parent.name}_atlas_{stamp}'
        page = build(
            manifest, args.basemap, args.translations,
            output, CITY, source_quotes=args.source_quotes, district_path=args.districts,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Could not build the latest Gold map: {exc}\n')

    if args.open and not webbrowser.open(page.resolve().as_uri()):
        print(f'Open this file in your browser: {page.resolve()}')


if __name__ == '__main__':
    main()
