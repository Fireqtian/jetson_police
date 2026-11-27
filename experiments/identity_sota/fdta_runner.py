"""Run the complete official FDTA checkpoint on an uncut camera clip.

The optional reference attention uses the upstream PyTorch implementation when
Jetson lacks the build toolkit. Model architecture, weights and associations
are unchanged. No previous identity pipeline heuristics are applied.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def bootstrap():
    sys.path.insert(0, str(ROOT / 'deps'))
    sys.path.insert(0, str(ROOT / 'external/FDTA'))


def reference_attention():
    # Upstream provides this exact mathematical implementation for validation.
    extension = types.ModuleType('MultiScaleDeformableAttention')
    def forward(value, spatial_shapes, level_start, locations, weights, step):
        from models.ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch
        return ms_deform_attn_core_pytorch(value, spatial_shapes, locations, weights)
    def backward(*args):
        raise RuntimeError('Reference adapter is inference-only')
    extension.ms_deform_attn_forward = forward
    extension.ms_deform_attn_backward = backward
    sys.modules['MultiScaleDeformableAttention'] = extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    model_root = Path(os.environ.get('IDENTITY_MODEL_DIR', str(ROOT.parents[1]/'models/identity')))
    parser.add_argument('--checkpoint', type=Path, default=model_root/'FDTA-DanceTrack.pth')
    parser.add_argument('--config', default='dancetrack')
    parser.add_argument('--attention', choices=('reference', 'compiled'), default='reference')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--miss-tolerance', type=int, help='Explicit processed-frame override')
    parser.add_argument('--lost-seconds', type=float, default=1.0)
    parser.add_argument('--tracks-only', action='store_true')
    parser.add_argument('--reset-on-cut', action='store_true')
    parser.add_argument('--sample-fps', type=float, default=8)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be absent or empty')
    args.output.mkdir(parents=True, exist_ok=True)
    bootstrap()
    import cv2
    import numpy as np
    import torch
    import torchvision
    import yaml
    from PIL import Image
    from torchvision.transforms import v2
    if args.attention == 'reference':
        reference_attention()
    from models.fdta import build
    from models.runtime_tracker import RuntimeTracker
    from utils.nested_tensor import nested_tensor_from_tensor_list
    config = yaml.safe_load((ROOT / f'external/FDTA/configs/{args.config}.yaml').read_text())
    # Full FDTA checkpoint contains the complete backbone. Avoid downloading an
    # unrelated ImageNet initialization that is immediately overwritten.
    original_resnet = torchvision.models.resnet50
    def no_download(*values, **kwargs):
        kwargs['weights'] = None
        return original_resnet(*values, **kwargs)
    torchvision.models.resnet50 = no_download
    try:
        model, _ = build(config)
    finally:
        torchvision.models.resnet50 = original_resnet
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint['model']
    model.load_state_dict(state, strict=True)
    model = model.eval().cuda()
    print(json.dumps({'stage':'model_ready','parameters':sum(p.numel() for p in model.parameters()),
                      'attention':args.attention,'checkpoint_bytes':args.checkpoint.stat().st_size}),flush=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError('Cannot open input video')
    fps = capture.get(cv2.CAP_PROP_FPS)
    sys.path.insert(0, str(PROJECT))
    from identity_time import effective_fps, duration_frames
    output_fps = effective_fps(fps, args.sample_fps)
    width,height = int(capture.get(3)),int(capture.get(4))
    def make_tracker():
        return RuntimeTracker(model, (height,width),
            use_sigmoid=config['USE_FOCAL_LOSS'], assignment_protocol=config['ASSIGNMENT_PROTOCOL'],
            miss_tolerance=args.miss_tolerance if args.miss_tolerance is not None else duration_frames(args.lost_seconds, output_fps),
            det_thresh=config['DET_THRESH'],newborn_thresh=config['NEWBORN_THRESH'],id_thresh=config['ID_THRESH'],
            area_thresh=config['AREA_THRESH'],only_detr=False,dtype=torch.float32)
    tracker = make_tracker()
    transform = v2.Compose([v2.Resize(size=800,max_size=config['INFERENCE_MAX_LONGER']),v2.ToImage(),
                           v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225])])
    scale = min(1.,1280/max(width,height));size=(int(width*scale)//2*2,int(height*scale)//2*2)
    writer=None if args.tracks_only else cv2.VideoWriter(str(args.output/'annotated.avi'),cv2.VideoWriter_fourcc(*'MJPG'),output_fps,size)
    if writer is not None and not writer.isOpened():raise RuntimeError('Cannot open video writer')
    count=0;input_frame=0;next_sample_time=0.;unique=set();latencies=[];began=time.monotonic();shot=1;previous=None
    if args.reset_on_cut:
        sys.path.insert(0,str(PROJECT))
        from identity_pipeline import shot_signature,is_cut
    try:
        with (args.output/'tracks.jsonl').open('w',encoding='utf-8') as output, (args.output/'mot.txt').open('w') as mot:
            with torch.inference_mode():
                while not args.max_frames or count < args.max_frames:
                    ok,frame=capture.read()
                    if not ok:break
                    source_frame=input_frame;input_frame+=1
                    source_time=source_frame/fps
                    if source_time+1e-9<next_sample_time:continue
                    next_sample_time+=1/output_fps
                    if args.reset_on_cut:
                        signature=shot_signature(frame)
                        if is_cut(previous,signature):tracker=make_tracker();shot+=1
                        previous=signature
                    tensor=transform(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
                    nested=nested_tensor_from_tensor_list([tensor]).to(torch.device('cuda'))
                    started=time.monotonic();tracker.update(nested);torch.cuda.synchronize()
                    latencies.append(time.monotonic()-started)
                    current=tracker.get_track_results();points=[]
                    for ident,score,box in zip(current['id'].tolist(),current['score'].tolist(),current['bbox'].tolist()):
                        x,y,w,h=box;ident=int(ident);unique.add(ident)
                        normalized=np.clip(np.array([x,y,x+w,y+h])/[width,height,width,height],0,1).tolist()
                        points.append({'person_id':f'P{ident+1:03d}','box':normalized,'score':score})
                        mot.write(f'{count+1},{ident+1},{x},{y},{w},{h},{score},-1,-1,-1\n')
                        color=((ident*71)%180+50,(ident*113)%180+50,(ident*37)%180+50)
                        cv2.rectangle(frame,(int(x),int(y)),(int(x+w),int(y+h)),color,2)
                        cv2.putText(frame,f'P{ident+1:03d}',(int(x),max(20,int(y)-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
                    output.write(json.dumps({'frame':source_frame,'time':source_frame/fps,'shot':shot,'points':points})+'\n');output.flush()
                    if writer is not None:writer.write(cv2.resize(frame,size))
                    count+=1
                    if count%10==0:print(json.dumps({'stage':'tracking','frame':count,'ids':len(unique),'elapsed':round(time.monotonic()-began,1)}),flush=True)
    finally:
        if writer is not None:writer.release()
        capture.release()
    summary={'model':'FDTA','frames':count,'fps':output_fps,'unique_ids':len(unique),'seconds':time.monotonic()-began,
             'mean_frame_seconds':float(np.mean(latencies)) if latencies else None,
             'attention':args.attention,'requested_fps':args.sample_fps,'source_fps':fps,
             'lost_seconds':tracker.miss_tolerance/output_fps,'miss_tolerance':tracker.miss_tolerance,'config':config,
             'note':'Identity count is not identity accuracy; compare with annotated occlusion episodes.'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
