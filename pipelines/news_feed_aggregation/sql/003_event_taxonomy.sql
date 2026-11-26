-- Canonical read interface for immutable historical payloads.
create or replace function news_ref.canonical_event_type(value text)
returns text language sql immutable returns null on null input
as $$ select case when value = 'protest' then 'mass_event' else value end $$;

create table if not exists news_ref.event_types (
 event_type text primary key,
 description text not null
);
insert into news_ref.event_types(event_type,description) values
 ('shooting','Gunfire incident'), ('attack_on_driver','Attack on a driver'),
 ('organised_crime','Organised crime'), ('riot','Riot'), ('looting','Looting'),
 ('blockade','Explicit road obstruction'), ('strike','Explicit work stoppage'),
 ('mass_event','Demonstration, march, rally, concert, match or other mass gathering'),
 ('arrest','Detention or arrest')
on conflict(event_type) do update set description=excluded.description;

create or replace view silver.canonical_mentions as
 select city,layer,run_id,row_index,page_id,
 news_ref.canonical_event_type(event_type) as event_type,event_date,
 case when payload ? 'event_type' then coalesce(
   jsonb_set(payload,'{event_type}',to_jsonb(news_ref.canonical_event_type(payload->>'event_type'))),payload)
   else payload end as payload
 from silver.mentions;

create or replace view gold.canonical_places as
 select city,layer,run_id,row_index,source_row_index,status,
 case when payload ? 'event_type' then coalesce(
   jsonb_set(payload,'{event_type}',to_jsonb(news_ref.canonical_event_type(payload->>'event_type'))),payload)
   else payload end as payload
 from gold.places;

create or replace view gold.latest_places as
 select p.* from gold.canonical_places p join news_ops.latest_runs r
 on r.city=p.city and r.layer='gold' and r.run_id=p.run_id;
