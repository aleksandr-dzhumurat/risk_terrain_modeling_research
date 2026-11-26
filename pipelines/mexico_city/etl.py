"""CDMX offline-by-default ETL. No implicit downloads, version selection or activation."""

import argparse
from pathlib import Path

import requests

from .audit import audit
from .ckan import action
from .gold import build
from .silver import silver
from .sources import bronze, canonical
from .versions import ROOT, digest, identifier, read_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=['discover', 'bronze', 'audit', 'silver', 'gold'])
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--plan', type=Path)
    p.add_argument('--snapshot-id', type=identifier)
    p.add_argument('--bronze-snapshot', type=identifier)
    p.add_argument('--silver-version', type=identifier)
    p.add_argument('--version', type=identifier)
    p.add_argument('--support', choices=['alcaldia', 'h3_8', 'h3_9'], default='alcaldia')
    p.add_argument('--osm-snapshot', type=identifier, help='local osm/<id> with manifest.json and pois.geojson')
    p.add_argument('--allow-download', action='store_true', help='authorize remote inputs or CKAN discovery explicitly')
    p.add_argument('--dry-run', action='store_true', help='validate basic arguments and print inputs; never access network')
    p.add_argument('--ckan-base')
    p.add_argument('--dataset')
    p.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    required = {'discover': ['ckan_base', 'dataset', 'out'], 'bronze': ['snapshot_id', 'plan'], 'audit': ['bronze_snapshot'],
                'silver': ['bronze_snapshot', 'version', 'plan'], 'gold': ['silver_version', 'version']}
    for name in required[a.stage]:
        if getattr(a, name) is None:
            p.error(f'--{name.replace("_", "-")} is required for {a.stage}')
    plan = read_json(a.plan) if a.plan else None
    if a.stage == 'bronze':
        canonical(plan['resources'])
    if a.dry_run:
        print(f'CDMX_DRY_RUN stage={a.stage} root={a.root} network=disabled')
        return
    if a.stage == 'discover':
        if not a.allow_download:
            p.error('CKAN discovery requires --allow-download')
        if a.out.exists():
            p.error('Refusing to overwrite catalog metadata')
        with requests.Session() as client:
            _, raw = action(client, a.ckan_base, 'package_show', id=a.dataset)
        with a.out.open('xb') as f:
            f.write(raw)
        return
    snapshots = a.root / 'bronze/snapshots'
    if a.stage == 'bronze':
        bronze(plan, snapshots / a.snapshot_id, base=a.plan.parent, allow_download=a.allow_download)
    elif a.stage == 'audit':
        audit(snapshots / a.bronze_snapshot, a.root / 'reports/source_audit' / a.bronze_snapshot, plan)
    elif a.stage == 'silver':
        silver(snapshots / a.bronze_snapshot, a.root / 'versions/silver' / a.version, plan, plan_sha256=digest(a.plan))
    else:
        osm = a.root / 'osm' / a.osm_snapshot if a.osm_snapshot else None
        build(a.root / 'versions/silver' / a.silver_version, a.root / 'versions/gold' / a.version,
              support=a.support, osm_source=osm / 'pois.geojson' if osm else None,
              osm_plan=read_json(osm / 'manifest.json') if osm else None)
    print(f'CDMX_{a.stage.upper()}_DONE')


if __name__ == '__main__':
    main()
