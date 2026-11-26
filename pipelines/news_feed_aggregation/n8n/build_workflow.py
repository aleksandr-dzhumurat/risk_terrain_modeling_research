"""Export credential-free n8n daily Mexico City Bronze workflow."""
import hashlib
import json
from pathlib import Path
import uuid

from ..cities import CITIES

HERE = Path(__file__).parent
CLAIM_SQL = """with parameters as (select $1::jsonb as plan),
claimed as (
 insert into news_ops.collection_claims(city,collection_key,run_id,lease_until)
 select plan->>'city',plan->>'collection_key',plan->>'run_id',now()+interval '30 minutes'
 from parameters
 where not exists(select 1 from news_ops.runs r where r.city=plan->>'city' and r.layer='bronze'
   and r.status='complete' and r.config->>'collection_key'=plan->>'collection_key')
 on conflict(city,collection_key) do update set run_id=excluded.run_id,lease_until=excluded.lease_until
 where news_ops.collection_claims.lease_until < now()
 returning city,collection_key,run_id
)
select plan from parameters join claimed on claimed.run_id=plan->>'run_id';"""


def build():
    config=json.loads(HERE.parent.joinpath('queries_mexico_city.json').read_text())
    config_hash=hashlib.sha256(json.dumps({'queries':config,'max_results':20,'version':'n8n_daily_v1'},sort_keys=True).encode()).hexdigest()
    prepare=HERE.joinpath('prepare_mexico_city.js').read_text().replace('__CONFIG_HASH__',config_hash)
    prepare=prepare.replace('__CITY_CONFIG__',json.dumps(CITIES['mexico_city'],ensure_ascii=False)).replace('__QUERIES__',json.dumps(config['queries'],ensure_ascii=False))
    def node(name,kind,position,parameters,version=1,**extra):
        return {'id':str(uuid.uuid5(uuid.NAMESPACE_URL,'newsfeed/bronze/mexico_city/'+name)),
                'name':name,'type':'n8n-nodes-base.'+kind,'typeVersion':version,
                'position':position,'parameters':parameters,**extra}
    nodes=[node('Daily 10 AM Belgrade','scheduleTrigger',[0,0],{'rule':{'interval':[
        {'field':'cronExpression','expression':'0 0 10 * * *'}]}},1.2),
        node('Manual run','manualTrigger',[0,220],{}),
        node('Prepare Mexico City','code',[260,100],{'jsCode':prepare},2),
        node('Claim daily period','postgres',[520,100],{'operation':'executeQuery','query':CLAIM_SQL,
            'options':{'queryReplacement':'={{ [JSON.stringify($json)] }}'}},2.6),
        node('Search queries','code',[780,100],{'jsCode':HERE.joinpath('expand_queries.js').read_text()},2),
        node('Tavily Search','httpRequest',[1040,100],{'method':'POST','url':'https://api.tavily.com/search',
            'authentication':'genericCredentialType','genericAuthType':'httpHeaderAuth',
            'sendBody':True,'specifyBody':'json','jsonBody':'={{ JSON.stringify($json.request) }}',
            'options':{'timeout':90000,'response':{'response':{'fullResponse':True,'neverError':True,'responseFormat':'json'}},
                       'batching':{'batch':{'batchSize':1,'batchInterval':1000}}}},4.2,
             onError='continueRegularOutput'),
        node('Assemble Bronze','code',[1300,100],{'jsCode':HERE.joinpath('assemble_bronze.js').read_text()},2),
        node('Publish Bronze to Neon','postgres',[1560,100],{'operation':'executeQuery',
            'query':'select news_ops.publish_daily_bronze($1::jsonb) as result;',
            'options':{'queryReplacement':'={{ [JSON.stringify($json)] }}'}},2.6),
        node('Bronze workflow notes','stickyNote',[260,-300],{'content':
             '## Mexico City · Bronze\nDaily 10:00 Europe/Belgrade (DST-aware).\nPrevious completed calendar day in America/Mexico_City.\n'
             f'{len(config["queries"])} Tavily Search queries; max 20 results/query; no automatic retry.\n'
             'Neon claim/period dedup before paid calls; atomic publication of runs, publications and artifacts.\nRequires SQL migrations 001–004, Postgres credential and Header Auth: Authorization = Bearer <Tavily key>.\nCredentials are not included in this export. Publish only after configuring them.',
            'height':260,'width':700},1)]
    edges=[('Daily 10 AM Belgrade','Prepare Mexico City'),('Manual run','Prepare Mexico City'),
           ('Prepare Mexico City','Claim daily period'),('Claim daily period','Search queries'),
           ('Search queries','Tavily Search'),('Tavily Search','Assemble Bronze'),
           ('Assemble Bronze','Publish Bronze to Neon')]
    connections={}
    for source,target in edges:
        connections[source]={'main':[[{'node':target,'type':'main','index':0}]]}
    return {'name':'Bronze · Mexico City · Daily 10:00 Belgrade', 'nodes':nodes,'connections':connections,
            'settings':{'executionOrder':'v1','timezone':'Europe/Belgrade','executionTimeout':1500,
                        'saveDataErrorExecution':'all','saveDataSuccessExecution':'all'},
            'active':False,'pinData':{}}


if __name__=='__main__':
    target=HERE/'bronze_mexico_city_daily.json'
    target.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n')
    print(target)
