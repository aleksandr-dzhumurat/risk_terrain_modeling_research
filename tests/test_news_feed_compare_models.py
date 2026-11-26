import json
import tempfile
import unittest
from pathlib import Path

from pipelines.news_feed_aggregation.compare_models import differences, incompatibilities, select_runs, compare, trace_url


def mention(**changes):
    return dict({'event_type':'protest','event_date':'2026-11-17','started_at':None,
                 'ongoing':None,'place_text':'Santa Fe','quote':'source text'},**changes)


def page(items=None,**changes):
    return dict({'page_id':'page','url':'https://example.org/news','status':'extracted',
                 'mentions':items if items is not None else [mention()], 'rejected_mentions':[],
                 'llm_input_text_sha256':'text','text_kind':'raw_content',
                 'validation_version':'v9'},**changes)


class CompareTests(unittest.TestCase):
    def test_quote_wording_and_mention_order_are_ignored(self):
        left=page([mention(),mention(place_text='Centro')])
        right=page([mention(place_text='Centro',quote='different words'),mention(quote='translation ignored here')])
        self.assertEqual(differences(left,right),[])
        self.assertEqual(differences(page([],status='not_relevant'),page([],status='insufficient_evidence')),[])

    def test_type_and_date_changes_pair_by_other_anchors(self):
        change=differences(page(),page([mention(event_type='arrest')]))[0]
        self.assertEqual(change['kind'],'feature_difference')
        self.assertEqual(change['changed_fields'],['event_type'])
        change=differences(page(),page([mention(event_date='2026-11-18')]))[0]
        self.assertEqual(change['changed_fields'],['event_date', 'event_day'])

    def test_validation_difference(self):
        rejected=page([],status='error',rejected_mentions=[{'mention':mention(),'mention_index':0,'reason_codes':['quote_not_in_editorial_text']}])
        self.assertEqual(differences(page(),rejected)[0]['kind'],'validation_difference')

    def test_duplicate_counts_and_ambiguous_events_not_silently_merged(self):
        changes=differences(page([mention(),mention()]),page())
        self.assertEqual([x['kind'] for x in changes],['only_left'])
        changes=differences(page([mention(place_text='A'),mention(place_text='B')]),page([mention(place_text='C'),mention(place_text='D')]))
        self.assertTrue(all(x['kind'] in {'only_left','only_right'} for x in changes))
        self.assertEqual(len(changes),4)

    def test_equivalent_time_offsets(self):
        self.assertEqual(differences(page([mention(started_at='2026-11-17T12:00:00Z')]),page([mention(started_at='2026-11-17T06:00:00-06:00')])),[])

    def make_run(self,root,name,model,finished,body=None,**config_changes):
        path=root/name;path.mkdir()
        config=dict({'city':'mexico_city','model_requested':model,'bronze_run_id':'bronze',
                     'prompt_sha256':'prompt','response_mode':'json_schema','input_sha256':{'source':'hash'},'trace_id':'trace'},**config_changes)
        (path/'run.json').write_text(json.dumps(config))
        (path/'manifest.json').write_text(json.dumps({'status':'partial','finished_at':finished}))
        (path/'page.json').write_text(json.dumps(body or page()))
        return path,config

    def test_latest_model_variant_and_only_disagreements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.make_run(root,'a_old','mini','2026-11-25T09:00:00Z')
            self.make_run(root,'a_new','mini','2026-11-25T10:00:00Z')
            self.make_run(root,'b','new-model','2026-11-25T11:00:00Z',page([mention(event_type='arrest')]))
            left=select_runs(root,'mini');right=select_runs(root,'new-model')
            self.assertEqual(left['bronze'][0].name,'a_new')
            cases,excluded,summary=compare(left,right)
            self.assertEqual(len(cases),1);self.assertEqual(excluded,[])
            self.assertEqual(summary['disagreement_pages'],1)

    def test_different_prompts_and_technical_failures_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            left=self.make_run(root,'a','mini','2026-11-25T09:00:00Z')
            right=self.make_run(root,'b','new-model','2026-11-25T10:00:00Z',prompt_sha256='different')
            cases,excluded,_=compare({'bronze':left},{'bronze':right})
            self.assertFalse(cases);self.assertEqual(excluded[0]['reason'],'incompatible_inputs')
            (right[0]/'page.json').write_text(json.dumps(page([],status='error',reason='LLMError')))
            cases,excluded,_=compare({'bronze':left},{'bronze':right})
            self.assertFalse(cases);self.assertEqual(excluded[0]['reason'],'technical_failure')

    def test_revalidated_response_actual_input_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            origin=self.make_run(root,'old','mini','2026-11-25T09:00:00Z',page(llm_input_text_sha256='markdown'))
            left=self.make_run(root,'revalidated','mini','2026-11-25T10:00:00Z',page(response_reused=True,reused_from=str(origin[0])))
            right=self.make_run(root,'other','new-model','2026-11-25T11:00:00Z')
            problems=incompatibilities(left[0],page(response_reused=True,reused_from=str(origin[0])),right[0],page())
            self.assertIn('different_inference_llm_input_text_sha256',problems)

    def test_trace_link_not_public_share_link(self):
        link=trace_url('https://smith.langchain.com/o/org/projects/p/project',{'trace_id':'root'},{'trace_id':'child'})
        self.assertIn('peek=child',link);self.assertIn('peeked_trace=root',link)
