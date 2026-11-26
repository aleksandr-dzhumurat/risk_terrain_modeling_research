-- Local news pipeline snapshots, city-isolated and append-only.
create schema if not exists news_ops;
create schema if not exists bronze;
create schema if not exists silver;
create schema if not exists gold;
create schema if not exists news_ref;

create table if not exists news_ref.city_config (
 city text primary key, config jsonb not null, updated_at timestamptz not null default now()
);
create table if not exists news_ops.runs (
 city text not null references news_ref.city_config(city),
 layer text not null check (layer in ('bronze','silver','gold')),
 run_id text not null, status text not null check (status in ('complete','partial')),
 finished_at timestamptz not null, manifest jsonb not null, config jsonb not null,
 snapshot_sha256 text not null, imported_at timestamptz not null default now(),
 primary key(city,layer,run_id)
);
create table if not exists news_ops.lineage (
 city text not null, layer text not null, run_id text not null,
 source_layer text not null, source_run_id text not null,
 primary key(city,layer,run_id),
 foreign key(city,layer,run_id) references news_ops.runs(city,layer,run_id),
 foreign key(city,source_layer,source_run_id) references news_ops.runs(city,layer,run_id),
 check ((layer='silver' and source_layer='bronze') or (layer='gold' and source_layer='silver'))
);
create table if not exists bronze.artifacts (
 city text not null, layer text not null default 'bronze' check(layer='bronze'),
 run_id text not null, path text not null, sha256 text not null, content bytea not null,
 primary key(city,run_id,path),
 foreign key(city,layer,run_id) references news_ops.runs(city,layer,run_id)
);
-- All Silver/Gold response, rejection, prompt and provenance artifacts are retained too.
create table if not exists news_ops.artifacts (
 city text not null, layer text not null check(layer in ('silver','gold')),
 run_id text not null, path text not null, sha256 text not null, content bytea not null,
 primary key(city,layer,run_id,path),
 foreign key(city,layer,run_id) references news_ops.runs(city,layer,run_id)
);
create table if not exists silver.mentions (
 city text not null, layer text not null default 'silver' check(layer='silver'),
 run_id text not null, row_index integer not null check(row_index>=0),
 page_id text, event_type text, event_date date, payload jsonb not null,
 primary key(city,run_id,row_index),
 foreign key(city,layer,run_id) references news_ops.runs(city,layer,run_id)
);
create table if not exists gold.places (
 city text not null, layer text not null default 'gold' check(layer='gold'),
 run_id text not null, row_index integer not null check(row_index>=0),
 source_row_index integer not null, status text not null, payload jsonb not null,
 primary key(city,run_id,row_index),
 foreign key(city,layer,run_id) references news_ops.runs(city,layer,run_id)
);
create or replace view news_ops.latest_runs as
 select distinct on(city,layer) * from news_ops.runs
 order by city,layer,finished_at desc,run_id desc;
create or replace view gold.latest_places as
 select p.* from gold.places p join news_ops.latest_runs r
 on r.city=p.city and r.layer='gold' and r.run_id=p.run_id;
-- Restrict the n8n role using GRANT; do not give it schema ownership.
