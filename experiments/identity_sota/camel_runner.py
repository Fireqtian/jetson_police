"""CAMELTrack + KPR + YOLO11x-pose with conservative old-ID recovery.

Uses the upstream tracker and KPR preprocessing. Checkpoint loading compatibility
is scoped to the two official, locally downloaded checkpoint paths.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import sys

from probe_camel import ROOT  # Sets isolated dependency/cache paths before imports.
import cv2
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from ultralytics import YOLO
from yacs.config import CfgNode as CN

MODEL_ROOT=Path(os.environ.get('IDENTITY_MODEL_DIR', str(Path(__file__).resolve().parents[2]/'models/identity')))


@contextmanager
def official_checkpoint_compatibility(paths):
    original = torch.load
    allowed = {Path(p).resolve() for p in paths}
    def load(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() in allowed:
            kwargs.setdefault('weights_only', False)
        return original(path, *args, **kwargs)
    torch.load = load
    try:
        yield
    finally:
        torch.load = original


class KPR:
    def __init__(self, checkpoint):
        from torchreid.scripts.builder import build_config, build_model
        from torchreid.data import ImageDataset
        from torchreid.data.datasets.keypoints_to_masks import KeypointsToMasks
        from torchreid.data.transforms import build_transforms
        from torchreid.utils.tools import extract_test_embeddings
        self.ImageDataset = ImageDataset
        self.extract = extract_test_embeddings
        # Same inference overrides as the official TrackLab KPReId module.
        cfg = CN({'model': {'load_weights': str(checkpoint), 'pretrained': False,
                           'discard_test_params': False, 'save_model_flag': False,
                           'kpr': {'keypoints': {'enabled': False}},
                           'transreid': {'sie_camera': False},
                           'promptable_trans': {'masks_prompting': False}},
                  'data': {'save_dir': str(ROOT/'cache/kpr-output'),
                           'sources': ['market1501'], 'targets': ['market1501']},
                  'project': {'logger': {'use_wandb': False}, 'job_id': 0}})
        with official_checkpoint_compatibility([checkpoint]):
            cfg = build_config(config=cfg, training_enabled=False)
            self.model = build_model(cfg, 0, verbose=True).eval()
        # Upstream intentionally discards training-only identity classifiers.
        # Fail if any actual feature extractor tensor was not loaded exactly.
        raw = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
        weights = {k.removeprefix('module.'): v for k,v in raw.items()}
        model = self.model.module if hasattr(self.model, 'module') else self.model
        unloaded = [k for k,v in model.state_dict().items()
                    if k not in weights or weights[k].shape != v.shape
                    or not torch.equal(weights[k].cpu(), v.cpu())]
        non_classifier = [k for k in unloaded if 'classifier' not in k]
        if non_classifier:
            raise RuntimeError(f'Unloaded KPR feature weights: {non_classifier}')
        print(json.dumps({'stage':'kpr_loaded', 'parameters':sum(p.numel() for p in model.parameters()),
                          'unloaded_classifier_tensors':unloaded}),flush=True)
        self.cfg = cfg
        kp = cfg.model.kpr.keypoints
        self.prompt = KeypointsToMasks(mode=kp.prompt_masks,vis_thresh=kp.vis_thresh,vis_continous=kp.vis_continous)
        self.target = KeypointsToMasks(mode=kp.target_masks,vis_thresh=kp.vis_thresh,vis_continous=False)
        masks = cfg.model.kpr.masks
        _,self.transforms,self.target_preprocess,self.prompt_preprocess = build_transforms(
            cfg.data.height,cfg.data.width,cfg,transforms=cfg.data.transforms,
            norm_mean=cfg.data.norm_mean,norm_std=cfg.data.norm_std,remove_background_mask=False,
            masks_preprocess=masks.preprocess,softmax_weight=masks.softmax_weight,
            background_computation_strategy=masks.background_computation_strategy,
            mask_filtering_threshold=masks.mask_filtering_threshold,train_dir=None,verbose=False)

    @torch.no_grad()
    def __call__(self, rgb, boxes):
        samples=[]
        for box in boxes:
            l,t,r,b=np.round(box).astype(int)
            l=max(0,l);t=max(0,t);r=min(rgb.shape[1],max(l+1,r));b=min(rgb.shape[0],max(t+1,b))
            sample=self.ImageDataset.getitem({'image':rgb[t:b,l:r]},self.cfg,
                self.prompt,self.prompt_preprocess,self.target,self.target_preprocess,
                self.transforms,load_masks=True)
            samples.append(sample['image'])
        outputs=self.model(images=torch.stack(samples).cuda())
        embeddings,visibility,_,_=self.extract(outputs,self.cfg.model.kpr.test_embeddings)
        return embeddings.cpu().numpy(),visibility.cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-frames',type=int,default=0)
    parser.add_argument('--imgsz',type=int,default=1280)
    parser.add_argument('--tracks-only',action='store_true')
    parser.add_argument('--reset-on-cut',action='store_true')
    parser.add_argument('--sample-fps',type=float,default=8)
    parser.add_argument('--lost-seconds',type=float,default=5.0)
    parser.add_argument('--gallery-seconds',type=float,default=50/30)
    parser.add_argument('--no-recovery',action='store_true',help='Disable the conservative old-ID recovery for ablations')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'tracks.jsonl').exists():raise FileExistsError('Use a new output directory')
    torch.set_num_threads(4)
    pose=YOLO(MODEL_ROOT/'yolo11x-pose.pt')
    kpr_path=MODEL_ROOT/'kpr_dancetrack_sportsmot_posetrack21_occludedduke_market_split0.pth.tar'
    kpr=KPR(kpr_path)
    from cameltrack import CAMELTrack
    checkpoint=MODEL_ROOT/'camel_bbox_app_kps_global.ckpt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    hparams=OmegaConf.create(saved['hyper_parameters'])
    hparams['_target_']='cameltrack.CAMEL'
    hparams.sim_threshold=.5  # Official global checkpoint inference config.
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():raise RuntimeError('Cannot open video')
    fps=cap.get(cv2.CAP_PROP_FPS);width=int(cap.get(3));height=int(cap.get(4))
    sys.path.insert(0,str(ROOT.parents[1]))
    from identity_time import effective_fps,duration_frames
    output_fps=effective_fps(fps,args.sample_fps)
    if not args.no_recovery:
        from identity_recovery import recovery_tracker
        CAMELTrack=recovery_tracker(CAMELTrack)
    tracker=CAMELTrack(CAMEL=hparams,device='cuda',min_det_conf=.4,min_init_det_conf=.6,
                      min_num_hits=0,max_wo_hits=duration_frames(args.lost_seconds,output_fps),
                      max_track_gallery_size=duration_frames(args.gallery_seconds,output_fps))
    tracker.CAMEL.load_state_dict(saved['state_dict'],strict=True)
    tracker.reset()
    del saved
    print(json.dumps({'stage':'camel_ready','parameters':sum(p.numel() for p in tracker.CAMEL.parameters()),
                      'input_columns':tracker.input_columns}),flush=True)
    scale=min(1.,1280/max(width,height));size=(int(width*scale)//2*2,int(height*scale)//2*2)
    writer=None if args.tracks_only else cv2.VideoWriter(str(args.output/'annotated.avi'),cv2.VideoWriter_fourcc(*'MJPG'),output_fps,size)
    if writer is not None and not writer.isOpened():raise RuntimeError('Cannot write video')
    count=0;source_frame=0;next_sample_time=0.;index=0;ids=set();latencies=[];began=time.monotonic();shot=1;previous=None
    if args.reset_on_cut:
        sys.path.insert(0,str(ROOT.parents[2]))
        from identity_pipeline import shot_signature,is_cut
    try:
        with (args.output/'tracks.jsonl').open('w') as output,(args.output/'mot.txt').open('w') as mot:
            with torch.no_grad():
                while not args.max_frames or count<args.max_frames:
                    ok,frame=cap.read()
                    if not ok:break
                    frame_number=source_frame;source_frame+=1
                    source_time=frame_number/fps
                    if source_time+1e-9<next_sample_time:continue
                    next_sample_time+=1/output_fps
                    if args.reset_on_cut:
                        signature=shot_signature(frame)
                        if is_cut(previous,signature):tracker.reset();shot+=1
                        previous=signature
                    start=time.monotonic()
                    pred=pose.predict(frame,imgsz=args.imgsz,conf=.4,iou=.7,device=0,verbose=False)[0]
                    boxes=pred.boxes.xyxy.cpu().numpy();confs=pred.boxes.conf.cpu().numpy()
                    keypoints=pred.keypoints.data.cpu().numpy()
                    rows=[]
                    if len(boxes):
                        embeddings,visibility=kpr(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),boxes)
                        for box,conf,kps,emb,vis in zip(boxes,confs,keypoints,embeddings,visibility):
                            x1,y1,x2,y2=box
                            rows.append({'bbox_ltwh':np.array([x1,y1,x2-x1,y2-y1]),'bbox_conf':float(conf),
                                         'keypoints_xyc':kps,'embeddings':emb,'visibility_scores':vis})
                    columns=['bbox_ltwh','bbox_conf','keypoints_xyc','embeddings','visibility_scores']
                    df=pd.DataFrame(rows,columns=columns,index=np.arange(index,index+len(rows)))
                    index+=len(rows)
                    detections=tracker.preprocess(frame,df,pd.Series({'id':count}))
                    if not args.no_recovery:
                        tracker.recovery_time=source_time;tracker.recovery_frame=frame_number;tracker.recovery_shot=shot
                    result=tracker.process(detections,df,pd.DataFrame())
                    torch.cuda.synchronize();latencies.append(time.monotonic()-start)
                    points=[]
                    if len(result):
                        for det_index,row in result.iterrows():
                            ident=int(row.track_id);ids.add(ident)
                            det=df.loc[det_index];x,y,w,h=det.bbox_ltwh
                            box=np.clip(np.array([x,y,x+w,y+h])/[width,height,width,height],0,1).tolist()
                            points.append({'person_id':f'P{ident:03d}','box':box,'score':det.bbox_conf})
                            mot.write(f'{count+1},{ident},{x},{y},{w},{h},{det.bbox_conf},-1,-1,-1\n')
                            color=((ident*71)%180+50,(ident*113)%180+50,(ident*37)%180+50)
                            cv2.rectangle(frame,(int(x),int(y)),(int(x+w),int(y+h)),color,2)
                            cv2.putText(frame,f'P{ident:03d}',(int(x),max(20,int(y)-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
                    output.write(json.dumps({'frame':frame_number,'time':frame_number/fps,'shot':shot,'points':points})+'\n');output.flush()
                    if writer is not None:writer.write(cv2.resize(frame,size))
                    count+=1
                    if count%10==0:print(json.dumps({'stage':'tracking','frame':count,'ids':len(ids),
                                                   'elapsed':round(time.monotonic()-began,1)}),flush=True)
    finally:
        cap.release()
        if writer is not None:writer.release()
    summary={'model':'CAMELTrack + KPR + YOLO11x-pose','frames':count,'fps':output_fps,'unique_ids':len(ids),
             'seconds':time.monotonic()-began,'mean_frame_seconds':float(np.mean(latencies)),
             'imgsz':args.imgsz,'requested_fps':args.sample_fps,'source_fps':fps,
             'lost_seconds':args.lost_seconds,'gallery_seconds':args.gallery_seconds,'sim_threshold':.5,
             'note':'Native observations before public-ID confirmation; recovery decisions are recorded in recovery.json.'}
    recovered=getattr(tracker,'recovery_events',[])
    summary['recovered_observations']=len(recovered)
    (args.output/'recovery.json').write_text(json.dumps({'version':1,'enabled':not args.no_recovery,'events':recovered},indent=2))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
