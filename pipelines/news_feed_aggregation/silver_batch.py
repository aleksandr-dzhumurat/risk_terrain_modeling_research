"""Pinned batch extraction over complete Bronze snapshots."""
import json
from .extract import extract_latest
from .postgres import bronze_identity, parse_timestamp
from .silver_batch_manifest import BatchManifest


def extract_single(client, bronze_root, silver_root, **kwargs):
    """Wrap a single extraction in the same pinned handoff as a full batch."""
    result = {}
    code = extract_latest(client, bronze_root, silver_root, result_out=result, **kwargs)
    folder = result['path']
    manifest = json.loads((folder / 'manifest.json').read_text())
    batch = BatchManifest(silver_root, kwargs.get('city', 'mexico_city'), [manifest['bronze_run_id']])
    batch.record(0, folder, result['reused'])
    batch.finish(manifest['n_pages_processed'] == manifest['n_pages_selected'])
    return code


def selected_runs(root, city):
    winners = {}
    for path in sorted(root.glob('*/run.json')):
        manifest_path = path.with_name('manifest.json')
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('status') != 'complete':
            continue
        config = json.loads(path.read_text())
        if config.get('city') != city:
            raise ValueError('Bronze city mismatch')
        identity = bronze_identity(config)
        started = parse_timestamp(config.get('started_at'))
        if started is None:
            raise ValueError('Invalid Bronze start timestamp')
        entry = (started,path.parent.name,path.parent)
        if identity not in winners or entry[:2] > winners[identity][:2]:
            winners[identity] = entry
    return [entry[2] for entry in sorted(winners.values())]


def extract_all(client, bronze_root, silver_root, *, city, limit=None, force=False, enrich_pages=False, response_mode='json_schema', revalidate_only=False, comparison_id=None, model_variant=None, bronze_batch_manifest=None):
    if bronze_batch_manifest is not None:
        from .bronze_batch_manifest import load_batch
        runs = load_batch(bronze_batch_manifest, city)
    else:
        runs = selected_runs(bronze_root,city)
    if not runs:
        raise ValueError('No complete Bronze runs for batch extraction')
    partial = 0
    batch = BatchManifest(silver_root, city, [r.name for r in runs])
    if bronze_batch_manifest is not None:
        from .silver_batch_manifest import digest
        batch.data['source_bronze_batch_manifest'] = str(bronze_batch_manifest.resolve())
        batch.data['source_bronze_batch_sha256'] = digest(bronze_batch_manifest)
        batch.save()
    print(f'Silver batch manifest: {batch.path}', flush=True)
    for index, run in enumerate(runs,1):
        print(f'BRONZE BATCH {index}/{len(runs)}: {run.name}',flush=True)
        result = {}
        try:
            partial += bool(extract_latest(client,bronze_root,silver_root,city=city,limit=limit,force=force,
                bronze_run=run,stop_on_provider_failure=True,enrich_pages=enrich_pages,response_mode=response_mode,
                revalidate_only=revalidate_only,comparison_id=comparison_id,model_variant=model_variant, result_out=result))
            batch.record(index - 1, result['path'], result['reused'])
        except BaseException as exc:
            if result.get('path') and (result['path'] / 'manifest.json').is_file():
                batch.record(index - 1, result['path'], result.get('reused', False))
            batch.data['runs'][index - 1]['error_type'] = type(exc).__name__
            batch.finish(False)
            raise
    print(f'SILVER BATCH DONE: Bronze runs={len(runs)}, partial={partial}')
    batch.finish(True)
    return 1 if partial else 0
