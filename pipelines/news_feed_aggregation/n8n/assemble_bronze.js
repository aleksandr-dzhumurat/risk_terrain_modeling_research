const plan = $('Claim daily period').first().json.plan;
const queries = $('Search queries').all();
const responses = $input.all();
const finished = $now.toUTC().toISO();
const publications = [], outcomes = [], artifacts = [];
for (let index = 0; index < responses.length; index++) {
  const query = queries[index].json;
  const reply = responses[index].json;
  const body = reply.body;
  const code = Number(reply.statusCode || 0);
  const success = code === 200 && body && Array.isArray(body.results) && !body.error && !body.detail
    && body.results.every(r => r && typeof r.url === 'string' && /^https?:\/\//i.test(r.url));
  const outcome = {query_id: query.query_id, status: success ? 'complete' : 'error',
    http_status: code || null, n_results: success ? body.results.length : 0,
    reported_credits: typeof body?.usage?.credits === 'number' ? body.usage.credits : null,
    error: success ? null : (code ? 'tavily_http_or_response_error' : 'transport_error')};
  outcomes.push(outcome);
  artifacts.push({path: query.query_id + '/request.json', text: JSON.stringify(query.request)});
  if (body !== undefined) artifacts.push({path: query.query_id + '/attempt_01.response.json', text: JSON.stringify(body)});
  artifacts.push({path: query.query_id + '/outcome.json', text: JSON.stringify(outcome)});
  if (!success) continue;
  for (let rank = 0; rank < body.results.length; rank++) {
    const result = body.results[rank];
    // n8n's Code sandbox does not expose the browser URL global.
    const hostname = result.url.replace(/^https?:\/\//i, '').split(/[/?#]/, 1)[0]
      .split('@').pop().replace(/:\d+$/, '');
    const rawDate = typeof result.published_date === 'string' ? result.published_date : null;
    // Missing date/timezone is NULL; do not invent a publication clock.
    const dated = rawDate && /(?:Z|[+-]\d{2}:?\d{2}|GMT|UTC)\s*$/i.test(rawDate) && !Number.isNaN(Date.parse(rawDate));
    const name = typeof result.source_name === 'string' ? result.source_name : (typeof result.publisher === 'string' ? result.publisher : null);
    publications.push({query_id: query.query_id, rank: rank + 1, source_url: result.url,
      source_domain: hostname.toLowerCase().replace(/^www\./, ''), source_name: name,
      published_at_raw: rawDate, published_at: dated ? new Date(rawDate).toISOString() : null,
      ingested_at: finished, ingested_at_basis: 'recorded', payload: result});
  }
}
const complete = outcomes.length === plan.queries.length && outcomes.every(q => q.status === 'complete');
const config = {...plan, endpoint: 'https://api.tavily.com/search', origin: 'n8n',
  requested_window: {depth_days: 1, start_date: plan.start_date, end_date: plan.end_date,
    timezone: plan.timezone, interval: '[start_date, end_date)'},
  query_ids: plan.queries.map(q => q.id)};
const manifest = {layer: 'bronze', city: plan.city, run_id: plan.run_id,
  status: complete ? 'complete' : 'partial', finished_at: finished, queries: outcomes,
  n_unique_urls: new Set(publications.map(p => p.source_url)).size,
  n_results: publications.length, n_queries: outcomes.length,
  reported_success_credits: outcomes.reduce((sum,q) => sum + (q.reported_credits || 0), 0),
  storage_format: 'n8n_json_v1', n8n_execution_id: plan.execution_id};
artifacts.push({path: 'run.json', text: JSON.stringify(config)});
artifacts.push({path: 'manifest.json', text: JSON.stringify(manifest)});
return [{json: {city:plan.city, run_id:plan.run_id, collection_key:plan.collection_key,
  city_config:plan.city_config, config, manifest, publications, artifacts}}];
