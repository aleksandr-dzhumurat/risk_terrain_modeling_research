const plan = $input.first().json.plan;
return plan.queries.map(q => ({json: {query_id: q.id, request: {
  query: q.query, topic: 'news', start_date: plan.start_date, end_date: plan.end_date,
  search_depth: 'basic', max_results: plan.max_results, include_answer: false,
  include_raw_content: 'text', include_published_date: true, filter_by_published_date: true,
  language: 'es', filter_by_language: true, include_usage: true, auto_parameters: false,
}}}));
