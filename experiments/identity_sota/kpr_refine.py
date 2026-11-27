"""Extract clean KPR galleries once, then associate all tracklets offline."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT))
from identity_refinement import Parameters, load_rows, select_crops, associate


def fingerprint(path):
    stat = path.stat()
    return {'path':str(path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}


def extract(video, tracks, cache, parameters):
    import cv2
    import numpy as np
    context = {'version':1,'video':fingerprint(video),'tracks':fingerprint(tracks),
               'selection_parameters':{key:value for key,value in asdict(parameters).items()
                   if key in ('max_crop_overlap','min_detection_score','min_crop_height',
                              'feature_interval_seconds','max_samples_per_identity')}}
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata']))
            if metadata['context'] == context:
                features = {(int(s),str(p),int(f)):(e,v) for (s,p,f),e,v in
                            zip(data['keys'],data['embeddings'],data['visibility'])}
                print(json.dumps({'stage':'reid','cached':True,'features':len(features)}),flush=True)
                return features, metadata
    rows = load_rows(tracks)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():raise RuntimeError('Cannot decode feature source video')
    selected = select_crops(rows, int(capture.get(3)), int(capture.get(4)), parameters)
    by_frame = {}
    for item in selected:by_frame.setdefault(item['frame'],[]).append(item)
    features = {}; records = []; rejected_blur = 0
    try:
        if selected:
            # Existing upstream wrapper: verified encoder weights, no new training.
            from camel_runner import KPR
            model_root = Path(os.getenv('IDENTITY_MODEL_DIR',str(PROJECT/'models/identity')))
            model = KPR(model_root/'kpr_dancetrack_sportsmot_posetrack21_occludedduke_market_split0.pth.tar')
            frame_number = 0; visited = 0
            while frame_number <= max(by_frame):
                ok, frame = capture.read()
                if not ok:raise RuntimeError('Video ended before a selected appearance frame')
                items = by_frame.get(frame_number,[]); frame_number += 1
                if not items:continue
                rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                height,width = frame.shape[:2]; clear = []
                for item in items:
                    x1,y1,x2,y2=np.round(np.asarray(item['box'])*[width,height,width,height]).astype(int)
                    crop=frame[max(0,y1):min(height,y2),max(0,x1):min(width,x2)]
                    sharpness=float(cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()) if crop.size else 0.
                    if sharpness < 8.:
                        rejected_blur+=1;continue
                    clear.append((item,[x1,y1,x2,y2],sharpness))
                for start in range(0,len(clear),16):
                    batch=clear[start:start+16]
                    embeddings, visibility = model(rgb,[box for _,box,_ in batch])
                    for (item,_,sharpness),embedding,visible in zip(batch,embeddings,visibility):
                        key=tuple(item['key']);features[key]=(embedding.astype('float32'),visible.astype('float32'))
                        records.append({'key':key,'time':item['time'],'quality':item['quality'],'sharpness':sharpness})
                visited+=len(items)
                print(json.dumps({'stage':'reid','processed':visited,'total':len(selected),
                                  'features':len(features)}),flush=True)
    finally:capture.release()
    metadata={'context':context,'selected_crops':len(selected),'rejected_blur':rejected_blur,
              'usable_crops':len(features),'records':records}
    cache.parent.mkdir(parents=True,exist_ok=True)
    temporary=cache.with_suffix('.tmp')
    with temporary.open('wb') as output:
        keys=list(features)
        np.savez_compressed(output,keys=np.asarray(keys,dtype='U120').reshape(-1,3),
                            embeddings=np.stack([features[k][0] for k in keys]) if keys else np.empty((0,0,0),np.float32),
                            visibility=np.stack([features[k][1] for k in keys]) if keys else np.empty((0,0),np.float32),
                            metadata=np.asarray(json.dumps(metadata)))
    temporary.replace(cache)
    return features,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--tracks',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--features',type=Path,required=True)
    args=parser.parse_args()
    started=time.monotonic();parameters=Parameters()
    features,metadata=extract(args.video,args.tracks,args.features,parameters)
    print(json.dumps({'stage':'refining'}),flush=True)
    rows,report=associate(load_rows(args.tracks),features,parameters)
    report['feature_selection']={k:v for k,v in metadata.items() if k!='records'}
    report['seconds']=round(time.monotonic()-started,3)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    temporary.replace(args.output)
    args.output.with_name('refinement.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'stage':'refining','accepted_links':report['accepted_links'],
                      'appearance_splits':report['appearance_splits'],'seconds':report['seconds']}),flush=True)


if __name__=='__main__':main()
