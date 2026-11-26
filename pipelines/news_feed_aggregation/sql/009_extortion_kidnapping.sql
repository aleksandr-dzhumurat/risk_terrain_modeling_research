-- Additional incident categories discovered by the Mexico City news feed.
insert into news_ref.event_types(event_type,description,is_active) values
 ('extortion','Coercive demand, including protection racketeering',true),
 ('kidnapping','Unlawful deprivation of liberty',true)
on conflict(event_type) do update set description=excluded.description,is_active=true;
