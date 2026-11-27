import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from identity_time import effective_fps,duration_frames
from identity_refinement import associate,select_crops,part_distance,feature_key,occlusion_spans
from identity_advanced import import_native_tracks


def feature(value):
    return np.tile(np.asarray(value,dtype=np.float32),(6,1)),np.ones(6,dtype=np.float32)


def point(pid,x=.1):
    return {'person_id':pid,'box':[x,.1,x+.2,.8],'score':.95}


def rows_for(sequence):
    return [{'frame':i*4,'time':i*.125,'shot':shot,'points':[point(pid,x) for pid,x in ids]}
            for i,(shot,ids) in enumerate(sequence)]


class SamplingTests(unittest.TestCase):
    def test_source_fps_and_seconds_are_respected(self):
        self.assertEqual(effective_fps(29.97,0),29.97)
        self.assertEqual(effective_fps(25,30),25)
        self.assertEqual(duration_frames(1,8),8)
        self.assertEqual(duration_frames(1,30),30)
        self.assertEqual(duration_frames(5,8),40)
        for fps,requested in [(math.nan,8),(30,-1),(30,True)]:
            with self.assertRaises(ValueError):effective_fps(fps,requested)

    def test_sampled_source_frames_do_not_fragment_visible_intervals(self):
        rows=rows_for([(1,[('P001',.1)])]*3+[(1,[])]+[(1,[('P001',.1)])])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'native.jsonl'
            source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            items,mapping,people,count,shots=import_native_tracks(source,root,5,lambda:False)
            self.assertEqual(len(items),2)
            self.assertEqual([len(t.points) for t in items],[3,1])
            self.assertEqual(len(people),1)
            self.assertEqual(people[0]['intervals'][0]['end'],.25)
            self.assertEqual(count,5)


class GlobalAssociationTests(unittest.TestCase):
    def features(self,rows,fn):
        return {feature_key(r,p):feature(fn(r,p)) for r in rows for p in r['points']}

    def test_rejoins_different_native_ids_without_dropping_any_detection(self):
        rows=rows_for([(1,[('P001',.1)])]*4+[(1,[])]*2+[(1,[('P008',.12)])]*4)
        before=sum(len(r['points']) for r in rows)
        refined,report=associate(rows,self.features(rows,lambda r,p:[1,0]))
        self.assertEqual(report['final_identities'],1)
        self.assertEqual(report['accepted_links'],1)
        self.assertEqual(before,sum(len(r['points']) for r in refined))
        self.assertEqual({p['source_native_id'] for r in refined for p in r['points']},{'P001','P008'})

    def test_simultaneous_people_and_different_shots_never_merge(self):
        simultaneous=rows_for([(1,[('P001',.1),('P002',.5)])]*5)
        _,report=associate(simultaneous,self.features(simultaneous,lambda r,p:[1,0]))
        self.assertEqual(report['final_identities'],2)
        shots=rows_for([(1,[('P001',.1)])]*4+[(2,[('P002',.1)])]*4)
        _,report=associate(shots,self.features(shots,lambda r,p:[1,0]))
        self.assertEqual(report['final_identities'],2)

    def test_ambiguous_lookalikes_are_not_forcibly_joined(self):
        rows=rows_for([(1,[('P001',.1)])]*4+[(1,[])]+[(1,[('P002',.1),('P003',.3)])]*4)
        _,report=associate(rows,self.features(rows,lambda r,p:[1,0]))
        self.assertEqual(report['final_identities'],3)
        self.assertGreater(report['uncertain_links'],0)

    def test_supported_mid_track_identity_swap_can_be_corrected(self):
        rows=rows_for([(1,[('P001',.1),('P002',.5)])]*10)
        def actual(r,p):
            first=p['person_id']=='P001'
            if r['frame']>=20:first=not first
            return [1,0] if first else [0,1]
        refined,report=associate(rows,self.features(rows,actual))
        self.assertEqual(report['appearance_splits'],2)
        self.assertEqual(report['accepted_links'],2)
        self.assertEqual(report['final_identities'],2)
        first=refined[0]['points'][0]['person_id']
        self.assertEqual(first,refined[-1]['points'][1]['person_id'])

    def test_native_identity_survives_long_gap_without_features(self):
        rows=rows_for([(1,[('P007',.1)])]*2+[(1,[])]*100+[(1,[('P007',.1)])]*2)
        _,report=associate(rows,{})
        self.assertEqual(report['final_identities'],1)
        self.assertEqual(report['accepted_links'],0)

    def test_short_ids_are_preserved_and_invisible_parts_do_not_supply_evidence(self):
        rows=rows_for([(1,[('P001',.1)])]*4+[(1,[])]*2+[(1,[('P002',.1)])])
        _,report=associate(rows,self.features(rows,lambda r,p:[1,0]))
        self.assertEqual(report['final_identities'],2)
        self.assertTrue(math.isinf(part_distance((np.ones((6,2)),np.zeros(6)),feature([1,0]))))

    def test_mixed_person_crops_are_excluded_from_the_gallery(self):
        rows=[{'frame':0,'time':0,'points':[point('P001'),point('P002')]}]
        self.assertEqual(select_crops(rows,1920,1080),[])
        rows[0]['points']=[point('P001')]
        self.assertEqual(len(select_crops(rows,1920,1080)),1)

    def test_overlap_review_ranges_end_at_visibility_or_shot_boundaries(self):
        rows=rows_for([(1,[('P001',.1),('P002',.11)])]*2+
                      [(2,[('P001',.1),('P002',.11)])]+[(2,[('P001',.1)])])
        spans=occlusion_spans(rows)
        self.assertEqual(len(spans),2)
        self.assertEqual([(s['shot'],s['start'],s['end']) for s in spans],[(1,0,.125),(2,.25,.25)])
        self.assertEqual(spans[0]['native_ids'],['P001','P002'])


class APISettingsTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import identity_api,config
        self.api=identity_api;self.temp=tempfile.TemporaryDirectory()
        self.config_patch=patch.object(config,'DATA_DIR',Path(self.temp.name));self.config_patch.start()
        identity_api._manager=None
        app=FastAPI()
        @app.middleware('http')
        async def actor(request,next):
            request.state.actor='test';return await next(request)
        app.include_router(identity_api.router);self.client=TestClient(app)
        self.ready=patch.object(identity_api,'status',return_value={'ready':True,
            'reid_available':{'x0_5':True,'x1_0':True},'tracking_models':{m:{'available':True} for m in ['legacy','fdta','camel']},
            'refinement_available':True});self.ready.start()
        self.audit=patch('audit.log_action');self.audit.start()

    def tearDown(self):
        if self.api._manager:self.api._manager.shutdown()
        self.api._manager=None;self.audit.stop();self.ready.stop();self.client.close()
        self.config_patch.stop();self.temp.cleanup()

    def test_requested_fps_and_refinement_are_persisted_without_forcing_eight(self):
        import identity_pipeline
        captured=[]
        def analyze(source,directory,options,update,cancelled):
            captured.append(options)
            result={'persons':[],'warnings':[],'wall_seconds':.1}
            identity_pipeline.write_json(directory/'result.json',result);return result
        with patch.object(identity_pipeline,'analyze',side_effect=analyze):
            for fps in [0,8,15,30]:
                response=self.client.post('/api/identity/jobs',files={'file':('test.mp4',b'video','video/mp4')},
                    data={'tracking_model':'fdta','sample_fps':fps,'refine_identity':'true'})
                self.assertEqual(response.status_code,200,response.text)
                key=response.json()['id']
                for _ in range(100):
                    data=self.client.get('/api/identity/jobs/'+key).json()
                    if data['status']=='completed':break
                    time.sleep(.01)
                self.assertEqual(data['options']['sample_fps'],fps)
                self.assertTrue(data['options']['refine_identity'])
            self.assertEqual([o['sample_fps'] for o in captured],[0,8,15,30])

    def test_invalid_fps_or_unsupported_legacy_refinement_is_rejected(self):
        for form in [{'sample_fps':-1},{'sample_fps':241},{'tracking_model':'legacy','refine_identity':'true'}]:
            response=self.client.post('/api/identity/jobs',files={'file':('test.mp4',b'video','video/mp4')},data=form)
            self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(self.client.get('/api/identity/jobs').json()['items'],[])


if __name__=='__main__':unittest.main()
