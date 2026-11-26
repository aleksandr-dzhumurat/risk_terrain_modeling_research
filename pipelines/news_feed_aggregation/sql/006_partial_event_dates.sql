-- Components remain in payload; the existing nullable date column needs no rewrite.
-- Use this view when building daily counts. Partial dates never get a synthetic day.
create or replace view silver.daily_eligible_mentions as
 select * from silver.canonical_mentions where event_date is not null;

create or replace view silver.partial_date_mentions as
 select * from silver.canonical_mentions
 where event_date is null and payload->>'event_month' is not null;
