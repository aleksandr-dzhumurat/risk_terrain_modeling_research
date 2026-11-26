-- Preserve historical payloads while exposing the unified events_v3 taxonomy.
create or replace function news_ref.canonical_event_type(value text)
returns text language sql immutable returns null on null input
as $$ select case when value in ('protest','riot','strike','blockade')
 then 'mass_event' else value end $$;

-- These rows are taxonomy definitions, not incident data.
delete from news_ref.event_types where event_type in ('protest','riot','strike','blockade');
insert into news_ref.event_types(event_type,description) values
 ('mass_event','Gathering, demonstration, riot, strike, road blockade, concert or match')
on conflict(event_type) do update set description=excluded.description;
