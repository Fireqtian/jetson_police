"""Conservative old-ID recovery using already computed KPR features."""
from collections import deque
import math

import numpy as np

from identity_refinement import part_distance


class RecoveryMemory:
    def __init__(self, max_gap=5., max_distance=.16, margin=.04):
        self.max_gap=max_gap;self.max_distance=max_distance;self.margin=margin
        self.tracks={}

    def observe(self, ident, time, box, feature=None):
        track=self.tracks.setdefault(ident, {'recent':deque(maxlen=2),'bank':deque(maxlen=12),'hits':0})
        track['hits']+=1;track['recent'].append((float(time),np.asarray(box,dtype=float)))
        if feature is not None and (not track['bank'] or time-track['bank'][-1][0]>=.24):
            track['bank'].append((float(time),feature))

    def near(self, track, box, time):
        recent=track['recent'];last_time,last=recent[-1];gap=time-last_time
        if not 0 < gap <= self.max_gap:return False
        box=np.asarray(box);height=max(.02,(last[3]-last[1]+box[3]-box[1])/2)
        ratio=(box[3]-box[1])/max(.01,last[3]-last[1])
        if not .5 <= ratio <= 2.:return False
        center=(last[:2]+last[2:])/2;target=(box[:2]+box[2:])/2
        return np.linalg.norm(target-center)/height <= .65+1.5*gap

    def propose(self, lost_ids, detections, time):
        """Require clean support, mutual uniqueness and a margin over lookalikes."""
        distances={}
        for ident,track in self.tracks.items():
            if track['hits']<3 or len(track['bank'])<2:continue
            for index,det in enumerate(detections):
                if not det['clean'] or not self.near(track,det['box'],time):continue
                values=sorted(part_distance(feature,det['feature']) for _,feature in track['bank'])
                score=float(np.mean(values[:2]))
                if math.isfinite(score):distances[(ident,index)]=score
        proposals=[]
        for (ident,index),distance in distances.items():
            if ident not in lost_ids or distance>self.max_distance:continue
            # Include already matched nearby tracks in the ambiguity test.
            rivals=[value for (other,j),value in distances.items() if j==index and other!=ident]
            alternatives=[value for (other,j),value in distances.items() if other==ident and j!=index]
            if (rivals and min(rivals)-distance<self.margin) or (alternatives and min(alternatives)-distance<self.margin):continue
            proposals.append({'track_id':ident,'detection':index,'appearance_distance':distance})
        return sorted(proposals,key=lambda edge:edge['appearance_distance'])


def clean_detections(boxes, scores, width, height, min_score=.6):
    width,height=float(width),float(height)
    boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
    if not len(boxes):return np.empty(0,dtype=bool)
    area=np.maximum(0.,boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    intersection=np.maximum(0.,np.minimum(boxes[:,None,2:],boxes[None,:,2:])-
                            np.maximum(boxes[:,None,:2],boxes[None,:,:2])).prod(axis=2)
    np.fill_diagonal(intersection,0.)
    overlap=(intersection/np.maximum(area[:,None],1e-9)).max(axis=1)
    return ((np.asarray(scores)>=min_score)&(overlap<=.4)&
            ((boxes[:,3]-boxes[:,1])*height>=32)&((boxes[:,2]-boxes[:,0])*width>=12))


def recovery_tracker(base):
    """Wrap upstream tracking without modifying the downloaded implementation."""
    class RecoveringTracker(base):
        def __init__(self,*args,**kwargs):
            self.recovery_events=[];self.recovery_time=0.;self.recovery_frame=0;self.recovery_shot=1
            super().__init__(*args,**kwargs)

        def reset(self):
            super().reset()
            self.recovery_memory=RecoveryMemory()

        def process(self,detections,detections_df,metadatas):
            result=super().process(detections,detections_df,metadatas)
            if len(result):
                boxes=[];scores=[];records=[]
                for index,row in result.iterrows():
                    det=detections_df.loc[index];x,y,w,h=det.bbox_ltwh
                    width,height=float(det.im_width),float(det.im_height)
                    box=np.asarray([x,y,x+w,y+h])/[width,height,width,height]
                    boxes.append(box);scores.append(det.bbox_conf);records.append((int(row.track_id),det))
                # All raw detections participate in contamination checking, not
                # just those that happened to obtain a native track ID.
                all_boxes=[]
                for _,det in detections_df.iterrows():
                    x,y,w,h=det.bbox_ltwh
                    width,height=float(det.im_width),float(det.im_height)
                    all_boxes.append(np.asarray([x,y,x+w,y+h])/[width,height,width,height])
                all_clean=clean_detections(all_boxes,detections_df.bbox_conf.to_numpy(),det.im_width,det.im_height)
                clear_by_index=dict(zip(detections_df.index,all_clean))
                for (index,row),box,(ident,det) in zip(result.iterrows(),boxes,records):
                    feature=(det.embeddings,det.visibility_scores) if clear_by_index[index] else None
                    self.recovery_memory.observe(ident,self.recovery_time,box,feature)
            live={int(track.id) for track in self.tracklets}
            self.recovery_memory.tracks={key:value for key,value in self.recovery_memory.tracks.items() if key in live}
            return result

        def associate_dets_to_trks(self,tracklets,detections):
            matched,unmatched_tracks,unmatched_dets,matrix=super().associate_dets_to_trks(tracklets,detections)
            if not unmatched_tracks or not unmatched_dets:return matched,unmatched_tracks,unmatched_dets,matrix
            def array(value):return value.detach().cpu().numpy()
            boxes=[];scores=[];features=[]
            for det in detections:
                x,y,w,h=array(det.bbox_ltwh)
                width,height=float(det.im_width),float(det.im_height)
                boxes.append(np.asarray([x,y,x+w,y+h])/[width,height,width,height])
                scores.append(float(det.bbox_conf));features.append((array(det.embeddings),array(det.visibility_scores)))
            clear=clean_detections(boxes,scores,width,height,min_score=.4)
            candidates=[{'box':box,'feature':feature,'clean':bool(clean)} for box,feature,clean in zip(boxes,features,clear)]
            lost_ids={int(tracklets[i].id) for i in unmatched_tracks}
            proposals=self.recovery_memory.propose(lost_ids,candidates,self.recovery_time)
            by_id={int(track.id):i for i,track in enumerate(tracklets)}
            extra=[];used_tracks=set();used_dets=set()
            for proposal in proposals:
                i=by_id[proposal['track_id']];j=proposal['detection']
                if j not in unmatched_dets or i in used_tracks or j in used_dets:continue
                extra.append((i,j));used_tracks.add(i);used_dets.add(j)
                # Upstream uses this field only as association audit metadata.
                matrix[i,j]=1-proposal['appearance_distance']
                self.recovery_events.append({'shot':self.recovery_shot,'frame':self.recovery_frame,
                    'time':self.recovery_time,'native_id':f'P{proposal["track_id"]:03d}',
                    'appearance_distance':round(proposal['appearance_distance'],6),
                    'reason':'unmatched_old_track_clean_appearance_and_motion'})
            if extra:matched=np.concatenate([np.asarray(matched).reshape(-1,2),np.asarray(extra)],axis=0).astype(int)
            return matched,[i for i in unmatched_tracks if i not in used_tracks],[j for j in unmatched_dets if j not in used_dets],matrix

    return RecoveringTracker
