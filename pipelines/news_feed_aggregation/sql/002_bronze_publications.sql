-- One row per search-result occurrence; repeated URLs retain their provenance.
create table if not exists bronze.publications (
 city text not null,
 layer text not null default 'bronze' check(layer='bronze'),
 run_id text not null,
 query_id text not null,
 rank integer not null check(rank>0),
 source_url text not null,
 source_domain text not null,
 source_name text,
 published_at timestamptz,
 published_at_raw text,
 ingested_at timestamptz not null,
 ingested_at_basis text not null check(ingested_at_basis in ('recorded','response_finished_at','run_finished_at')),
 imported_at timestamptz not null default now(),
 payload jsonb not null,
 primary key(city,run_id,query_id,rank),
 foreign key(city,layer,run_id) references news_ops.runs(city,layer,run_id)
);
create index if not exists publications_city_published_idx on bronze.publications(city,published_at desc);
create index if not exists publications_city_ingested_idx on bronze.publications(city,ingested_at desc);
create index if not exists publications_domain_idx on bronze.publications(source_domain);
