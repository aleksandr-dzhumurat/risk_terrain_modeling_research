-- One durable lease per city/day/config, acquired before paid Tavily calls.
create table if not exists news_ops.collection_claims (
 city text not null,
 collection_key text not null,
 run_id text not null,
 lease_until timestamptz not null,
 primary key(city,collection_key)
);

create or replace function news_ops.publish_daily_bronze(document jsonb)
returns jsonb language plpgsql as $$
declare
 existing_sha text;
 snapshot_sha text := encode(sha256(convert_to(document::text,'UTF8')),'hex');
 entry jsonb;
begin
 select snapshot_sha256 into existing_sha from news_ops.runs
 where city=document->>'city' and layer='bronze' and run_id=document->>'run_id';
 if found then
   if existing_sha<>snapshot_sha then raise exception 'Immutable snapshot differs'; end if;
   return jsonb_build_object('run_id',document->>'run_id','already_published',true);
 end if;
 -- The claim row is locked during publication; a stale worker cannot publish.
 perform 1 from news_ops.collection_claims
 where city=document->>'city' and collection_key=document->>'collection_key'
 and run_id=document->>'run_id' and lease_until > now() for update;
 if not found then raise exception 'Missing or expired collection lease'; end if;
 insert into news_ref.city_config(city,config) values(document->>'city',document->'city_config')
 on conflict(city) do nothing;
 insert into news_ops.runs(city,layer,run_id,status,finished_at,manifest,config,snapshot_sha256)
 values(document->>'city','bronze',document->>'run_id',document->'manifest'->>'status',
 (document->'manifest'->>'finished_at')::timestamptz,document->'manifest',document->'config',snapshot_sha);
 for entry in select * from jsonb_array_elements(document->'publications') loop
   insert into bronze.publications(city,run_id,query_id,rank,source_url,source_domain,
     source_name,published_at,published_at_raw,ingested_at,ingested_at_basis,payload)
   values(document->>'city',document->>'run_id',entry->>'query_id',(entry->>'rank')::integer,
     entry->>'source_url',entry->>'source_domain',entry->>'source_name',(entry->>'published_at')::timestamptz,
     entry->>'published_at_raw',(entry->>'ingested_at')::timestamptz,'recorded',entry->'payload');
 end loop;
 for entry in select * from jsonb_array_elements(document->'artifacts') loop
   insert into bronze.artifacts(city,run_id,path,sha256,content)
   values(document->>'city',document->>'run_id',entry->>'path',
     encode(sha256(convert_to(entry->>'text','UTF8')),'hex'),convert_to(entry->>'text','UTF8'));
 end loop;
 update news_ops.collection_claims set lease_until=now()
 where city=document->>'city' and collection_key=document->>'collection_key' and run_id=document->>'run_id';
 return jsonb_build_object('city',document->>'city','run_id',document->>'run_id',
   'status',document->'manifest'->>'status','publications',jsonb_array_length(document->'publications'));
end;
$$;
