const end = $now.setZone('America/Mexico_City').startOf('day');
const start = end.minus({days: 1});
return [{json: {
  city: 'mexico_city', started_at: $now.toUTC().toISO(),
  start_date: start.toISODate(), end_date: end.toISODate(),
  timezone: 'America/Mexico_City', schedule_timezone: 'Europe/Belgrade',
  execution_id: String($execution.id),
  run_id: 'n8n_' + $now.toUTC().toFormat("yyyyLLdd'T'HHmmssSSS'Z'") + '_' + String($execution.id),
  config_sha256: '__CONFIG_HASH__', city_config: __CITY_CONFIG__,
  queries: __QUERIES__,
  max_results: 20,
  collection_key: 'mexico_city:' + start.toISODate() + ':' + end.toISODate() + ':__CONFIG_HASH__',
}}];
