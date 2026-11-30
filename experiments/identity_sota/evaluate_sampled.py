"""Evaluate identity retention on explicitly annotated frames, not full-video IDF1."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a,b):
    a,b=np.array(a),np.array(b)
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(overlap/max(1e-9,np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-overlap))


def evaluate(annotation, tracks, threshold=.5):
    rows={r['frame']:r for r in tracks}
    if len(rows)!=len(tracks):raise ValueError('Duplicate frame records')
    width,height=annotation['annotation_space']
    by_person=defaultdict(list);details=[];unassigned=0
    for key,gt in sorted(annotation['frames'].items(),key=lambda item:int(item[0])):
        frame=int(key)
        if frame not in rows:raise ValueError(f'Missing evaluated frame {frame}; do not silently use different time points')
        predictions=[p for p in rows[frame]['points'] if p['person_id'] is not None]
        overlaps=np.array([[iou(np.array(g[1:])/[width,height,width,height],p['box']) for p in predictions] for g in gt])
        matched={}
        if predictions and gt:
            # First maximize valid matches, then their overlap. Invalid edges
            # must not displace a valid match merely to increase total IoU.
            score=np.where(overlaps>=threshold,1+overlaps/(min(overlaps.shape)+1),0)
            rr,cc=linear_sum_assignment(-score)
            matched={int(i):predictions[j]['person_id'] for i,j in zip(rr,cc) if overlaps[i,j]>=threshold}
        for i,g in enumerate(gt):
            assigned=matched.get(i)
            by_person[str(g[0])].append({'frame':frame,'prediction':assigned})
            if assigned is None:unassigned+=1
        details.append({'frame':frame,'matches':{str(g[0]):matched.get(i) for i,g in enumerate(gt)}})
    changes=0;fragments={};pair_counts=Counter();total=0
    for ident,values in by_person.items():
        valid=[x['prediction'] for x in values if x['prediction'] is not None]
        changes+=sum(a!=b for a,b in zip(valid,valid[1:]))
        fragments[ident]=len(set(valid))
        for value in values:
            total+=1
            if value['prediction'] is not None:pair_counts[(ident,value['prediction'])]+=1
    gt_ids=sorted(by_person);pred_ids=sorted({p for _,p in pair_counts})
    matrix=np.array([[pair_counts[(g,p)] for p in pred_ids] for g in gt_ids])
    correct=0
    if matrix.size:
        rr,cc=linear_sum_assignment(-matrix);correct=int(matrix[rr,cc].sum())
    # Explicitly call this sampled association consistency, not standard IDF1:
    # full per-frame GT and false-positive annotations are not available.
    start,end=annotation['recovery_endpoints'];endpoint=[]
    for ident,values in by_person.items():
        a=next((x['prediction'] for x in values if x['frame']==start),None)
        b=next((x['prediction'] for x in values if x['frame']==end),None)
        endpoint.append({'ground_truth_id':ident,'before':a,'after':b,'same_id':a is not None and a==b})
    return {'evaluated_frames':len(details),'gt_observations':total,'matched_observations':total-unassigned,
            'sampled_identity_changes':changes,'distinct_ids_per_gt':fragments,
            'sampled_best_global_mapping_correct':correct,'sampled_best_global_mapping_ratio':correct/total,
            'recovery_same_id':sum(x['same_id'] for x in endpoint),'recovery_total':len(endpoint),
            'recovery_details':endpoint,'frame_matches':details,'iou_threshold':threshold,
            'limits':'Selected-frame manual annotations, not full-sequence IDF1/HOTA. Missing detections count as failed recovery.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--tracks',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=evaluate(json.loads(args.annotations.read_text()),[json.loads(s) for s in args.tracks.read_text().splitlines()])
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':main()
