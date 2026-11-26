-- Physical attacks and fights without requiring theft or a driver victim.
insert into news_ref.event_types(event_type,description,is_active) values
 ('assault','Physical assault or fight, any victim; theft not required',true)
on conflict(event_type) do update set description=excluded.description,is_active=true;
