import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from identity_lifecycle import confirm
from identity_recovery import RecoveryMemory,clean_detections,recovery_tracker
from identity_advanced import import_native_tracks


def point(pid,x=.1):
    return {'person_id':pid,'box':[x,.1,x+.1,.6],'score':.9}


def rows(sequence):
    return [{'frame':i*4,'time':i*.125,'shot':1,'points':[point(pid) for pid in ids]}
            for i,ids in enumerate(sequence)]


def feature(vector):
    return np.tile(np.asarray(vector,dtype=np.float32),(6,1)),np.ones(6,np.float32)


class ConfirmationTests(unittest.TestCase):
    def test_three_of_five_confirms_and_backfills_without_losing_short_people(self):
        original=rows([['A','B'],[],['A'],['C'],['A']])
        prepared,audit=confirm(original)
        self.assertEqual(audit['confirmed_identities'],1)
        self.assertEqual(audit['tentative_identities'],2)
        self.assertEqual(audit['unassigned_observations'],2)
        self.assertEqual(prepared[0]['points'][0]['person_id'],'A')
        self.assertEqual(prepared[0]['points'][1]['person_id'],None)
        self.assertEqual(prepared[0]['points'][1]['candidate_id'],'B')
        self.assertEqual(sum(map(lambda r:len(r['points']),original)),sum(map(lambda r:len(r['points']),prepared)))

    def test_sparse_hits_cannot_confirm_by_accumulating_over_a_whole_video(self):
        _,audit=confirm(rows([['A'],[],[],['A'],[],[],['A']]))
        self.assertEqual(audit['confirmed_identities'],0)

    def test_shots_and_implausible_jumps_do_not_supply_confirmation_support(self):
        original=rows([['A'],['A'],['A']]);original[-1]['shot']=2
        self.assertEqual(confirm(original)[1]['confirmed_identities'],0)
        original=rows([['A'],['A'],['A']])
        for i,row in enumerate(original):row['points'][0]['box']=[.1+i*.35,.1,.15+i*.35,.2]
        self.assertEqual(confirm(original)[1]['confirmed_identities'],0)

    def test_import_retains_all_unconfirmed_observations_and_rejects_invalid_boxes(self):
        prepared,_=confirm(rows([['A','B'],['A'],['A']]))
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);source=root/'confirmed.jsonl'
            source.write_text(''.join(json.dumps(r)+'\n' for r in prepared),encoding='utf-8')
            _,_,people,count,_=import_native_tracks(source,root,3,lambda:False,allow_unconfirmed=True)
            saved=[json.loads(line) for line in (root/'observations.jsonl').read_text().splitlines()]
            self.assertEqual(len(people),1);self.assertEqual(count,3)
            pending=saved[0]['points'][1]
            self.assertIsNone(pending['tracklet']);self.assertEqual(pending['identity_status'],'tentative')
            prepared[0]['points'][1]['box']=[.8,.1,.2,.5]
            source.write_text(''.join(json.dumps(r)+'\n' for r in prepared),encoding='utf-8')
            with self.assertRaises(ValueError):import_native_tracks(source,root,3,lambda:False,allow_unconfirmed=True)

    def test_cancel_is_checked_during_confirmation(self):
        with self.assertRaises(InterruptedError):confirm(rows([['A']]*5),cancelled=lambda:True)

    def test_only_confirmed_people_reach_behaviour_generation(self):
        import cv2
        from identity_pipeline import finalize
        original=rows([['A','B'],['A'],['A'],['A']])
        for i,row in enumerate(original):row['frame']=i
        prepared,audit=confirm(original)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);source=root/'input.avi'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),8,(96,96))
            self.assertTrue(writer.isOpened())
            for _ in prepared:writer.write(np.full((96,96,3),120,np.uint8))
            writer.release();raw=root/'prepared.jsonl'
            raw.write_text(''.join(json.dumps(r)+'\n' for r in prepared),encoding='utf-8')
            segments,mapping,people,processed,shots=import_native_tracks(raw,root,4,lambda:False,allow_unconfirmed=True)
            with patch('identity_pipeline.describe_person',return_value={'status':'ready','summary':'visible'}) as describe:
                result=finalize(source,root,{'tracking_model':'camel','describe':True},lambda **kw:None,lambda:False,
                    fps=8,frame_index=4,width=96,height=96,sample_fps=8,processed=processed,shot=shots,
                    items=segments,mapping=mapping,people=people,decisions=[],uncertain=[],unassigned=audit['unassigned_observations'],began=time.monotonic())
            self.assertEqual(describe.call_count,1);self.assertEqual(result['timings']['description_calls'],1)
            output=[json.loads(line) for line in (root/'tracks.jsonl').read_text().splitlines()]
            self.assertEqual(len(output[0]['points']),2)
            self.assertIsNone(output[0]['points'][1]['person_id'])
            self.assertTrue((root/'annotated.mp4').is_file())
            # A clip with no confirmed person still produces a playable result
            # and must never call the VLM for its tentative boxes.
            tentative=rows([['B'],[],[],[]])
            for i,row in enumerate(tentative):row['frame']=i
            prepared,audit=confirm(tentative)
            raw.write_text(''.join(json.dumps(r)+'\n' for r in prepared),encoding='utf-8')
            segments,mapping,people,processed,shots=import_native_tracks(raw,root,4,lambda:False,allow_unconfirmed=True)
            with patch('identity_pipeline.describe_person',side_effect=AssertionError('Tentative person reached VLM')):
                result=finalize(source,root,{'tracking_model':'camel','describe':True},lambda **kw:None,lambda:False,
                    fps=8,frame_index=4,width=96,height=96,sample_fps=8,processed=processed,shot=shots,
                    items=segments,mapping=mapping,people=people,decisions=[],uncertain=[],unassigned=audit['unassigned_observations'],began=time.monotonic())
            self.assertEqual(result['persons'],[]);self.assertEqual(result['timings']['description_calls'],0)


class RecoveryTests(unittest.TestCase):
    def memory(self):
        memory=RecoveryMemory()
        for t in [0,.25,.5]:memory.observe(7,t,[.1,.1,.2,.6],feature([1,0]))
        return memory

    def detection(self,vector=(1,0),box=None):
        return {'box':box or [.12,.1,.22,.6],'feature':feature(vector),'clean':True}

    def test_recovers_clean_lost_identity_with_multiple_supporting_views(self):
        edges=self.memory().propose({7},[self.detection()],1.)
        self.assertEqual(len(edges),1);self.assertEqual(edges[0]['track_id'],7)

    def test_live_tracks_lookalikes_and_duplicate_detections_are_not_merged(self):
        memory=self.memory()
        self.assertEqual(memory.propose(set(),[self.detection()],1.),[])
        self.assertEqual(memory.propose({7},[self.detection(),self.detection()],1.),[])
        for t in [0,.25,.5]:memory.observe(8,t,[.12,.1,.22,.6],feature([1,0]))
        self.assertEqual(memory.propose({7},[self.detection()],1.),[])

    def test_old_far_or_different_appearance_does_not_recover(self):
        memory=self.memory()
        self.assertEqual(memory.propose({7},[self.detection()],6.),[])
        self.assertEqual(memory.propose({7},[self.detection((0,1))],1.),[])
        self.assertEqual(memory.propose({7},[self.detection(box=[.85,.1,.95,.6])],.625),[])

    def test_mixed_crops_are_excluded_but_low_score_clear_views_can_recover(self):
        self.assertEqual(clean_detections([[.1,.1,.2,.6],[.1,.1,.2,.6]],[.9,.9],640,480).tolist(),[False,False])
        self.assertEqual(clean_detections([[.1,.1,.2,.6]],[.5],640,480).tolist(),[False])
        self.assertEqual(clean_detections([[.1,.1,.2,.6]],[.5],640,480,min_score=.4).tolist(),[True])

    def test_wrapper_restores_before_birth_and_resets_memory_at_shot_cuts(self):
        import torch
        class Base:
            def __init__(self):self.reset()
            def reset(self):self.tracklets=[]
            def associate_dets_to_trks(self,tracks,dets):
                return np.empty((0,2),int),list(range(len(tracks))),list(range(len(dets))),torch.zeros((len(tracks),len(dets)))
        tracker=recovery_tracker(Base)();tracker.recovery_memory=self.memory();tracker.recovery_time=1.
        emb,vis=feature([1,0])
        detection=SimpleNamespace(bbox_ltwh=torch.tensor([76.8,48,64,240]),im_width=torch.tensor(640),im_height=torch.tensor(480),
            bbox_conf=torch.tensor(.5),embeddings=torch.tensor(emb),visibility_scores=torch.tensor(vis))
        matched,trks,dets,matrix=tracker.associate_dets_to_trks([SimpleNamespace(id=7)],[detection])
        self.assertEqual(matched.tolist(),[[0,0]]);self.assertEqual(trks,[]);self.assertEqual(dets,[])
        self.assertEqual(len(tracker.recovery_events),1)
        tracker.reset();self.assertEqual(tracker.recovery_memory.tracks,{})

    def test_wrapper_handles_tensor_image_sizes_and_untracked_overlapping_boxes(self):
        import pandas as pd
        import torch
        class Base:
            def __init__(self):self.reset()
            def reset(self):self.tracklets=[SimpleNamespace(id=7)]
            def process(self,detections,df,metadatas):return pd.DataFrame({'track_id':[7]},index=[0])
        tracker=recovery_tracker(Base)()
        emb,vis=feature([1,0])
        record={'bbox_ltwh':np.array([64,48,64,240]),'bbox_conf':.9,'embeddings':emb,'visibility_scores':vis,
                'im_width':torch.tensor(640),'im_height':torch.tensor(480)}
        frame=pd.DataFrame([record,record])
        tracker.process([],frame,pd.DataFrame())
        self.assertEqual(len(tracker.recovery_memory.tracks[7]['bank']),0)
        for t in [.25,.5,.75]:
            tracker.recovery_time=t;tracker.process([],frame.iloc[:1],pd.DataFrame())
        self.assertEqual(len(tracker.recovery_memory.tracks[7]['bank']),3)


if __name__=='__main__':unittest.main()
