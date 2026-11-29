"""Collect previous weekly Bronze windows, skipping completed matching snapshots."""
import argparse
import hashlib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .bronze_batch_manifest import find_matching, publish
from .cities import CITIES, layer_root
from .collect import main as collect_main, read_config, requested_window


def weekly_windows(since, end):
    if since >= end:
        raise ValueError('--since must be earlier than --end-date')
    while end > since:
        start = max(since, end - timedelta(days=7))
        yield start, end
        end = start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--since', type=date.fromisoformat, default=date(2026,9,1), help='Inclusive earliest date')
    parser.add_argument('--end-date', type=date.fromisoformat, default=date(2026,11,17), help='Exclusive end of newest backfill week')
    parser.add_argument('--out', type=Path, help='Bronze root; default is city-specific')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--provider', choices=('tavily', 'brave'), default='tavily')
    parser.add_argument('--max-results', type=int, choices=range(1,21), default=20)
    parser.add_argument('--attempts', type=int, choices=range(1,4), default=3)
    parser.add_argument('--timeout', type=int, default=90)
    parser.add_argument('--manifest-only', action='store_true', help='Pin existing matching complete periods; no API calls')
    parser.add_argument('--dry-run', action='store_true', help='Scan and print periods; no API calls or output writes')
    args = parser.parse_args(argv)
    try:
        if args.timeout <= 0:
            raise ValueError('--timeout must be positive')
        config_path = args.config or Path(__file__).with_name(CITIES[args.city]['queries_file'])
        config, raw = read_config(config_path)
        if config['city'] != args.city:
            raise ValueError('--city conflicts with query config')
        if args.since >= args.end_date:
            raise ValueError('--since must be earlier than --end-date')
        requested_window((args.end_date - args.since).days, args.end_date.isoformat(),
                         config['timezone'], datetime.now(UTC))
        windows = list(weekly_windows(args.since,args.end_date))
        root = args.out or layer_root('bronze',args.city)
        skipped, completed = 0, 0
        runs = []
        for start, end in windows:
            fingerprint = {'city':args.city,'start_date':start.isoformat(),'end_date':end.isoformat(),
                           'config_sha256':hashlib.sha256(raw).hexdigest(),
                           'query_ids':sorted(q['id'] for q in config['queries']), 'max_results':args.max_results}
            if args.provider == 'brave':
                fingerprint['provider'] = args.provider
            print(f'Period: {start} to {end} (exclusive)', flush=True)
            existing = find_matching(root, fingerprint)
            if existing:
                print(f'SKIPPED: matching complete snapshot: {existing}', flush=True)
                runs.append(existing)
                skipped += 1
                continue
            if args.manifest_only:
                raise ValueError('Missing complete period for --manifest-only')
            command = ['--city',args.city,'--config',str(config_path),'--out',str(root),
                       '--depth',str((end-start).days),'--date',end.isoformat(),
                       '--max-results',str(args.max_results),'--attempts',str(args.attempts),'--timeout',str(args.timeout)]
            if args.provider == 'brave':
                command.extend(['--provider', args.provider])
            if args.dry_run:
                print('PLANNED: uv run -m pipelines.news_feed_aggregation.collect ' + ' '.join(command))
                continue
            # Collector scans again while holding the per-city lock, closing the race
            # between the initial scan and another collector completing this period.
            if collect_main(command) != 0:
                print(f'BACKFILL STOPPED at {start} to {end}; rerun to resume. Completed={completed}, skipped={skipped}')
                return 1
            selected = find_matching(root, fingerprint)
            if selected is None:
                raise ValueError('Collector did not publish a matching complete snapshot')
            runs.append(selected)
            completed += 1
        print(f'BACKFILL {"PLAN" if args.dry_run else "DONE"}: periods={len(windows)}, completed={completed}, skipped={skipped}')
        if not args.dry_run:
            publish(root, args.city, runs, args.since, args.end_date)
        return 0
    except ValueError as exc:
        parser.exit(1, f'Backfill stopped: {exc}\n')
    except (OSError, KeyError) as exc:
        parser.exit(1, f'Backfill stopped ({type(exc).__name__}); check dates, run.json, manifests and configuration.\n')


if __name__ == '__main__':
    raise SystemExit(main())
