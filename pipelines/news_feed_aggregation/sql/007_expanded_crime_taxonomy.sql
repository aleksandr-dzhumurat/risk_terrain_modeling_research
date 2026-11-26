-- New extraction uses robbery for all victims, plus homicide and rape.
-- Historical driver attacks remain unchanged: assault does not establish theft.
alter table news_ref.event_types add column if not exists is_active boolean not null default true;
insert into news_ref.event_types(event_type,description,is_active) values
 ('robbery','Taking property using force or threats, any victim',true),
 ('homicide','Reported intentional killing, including murder and femicide',true),
 ('rape','Reported rape; not generic harassment or legal violations',true)
on conflict(event_type) do update set description=excluded.description,is_active=true;
update news_ref.event_types set is_active=false where event_type='attack_on_driver';
