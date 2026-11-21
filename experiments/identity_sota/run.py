#!/usr/bin/env python3
"""Launch one isolated experiment on the prepared Jetson development worktree."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
DEPLOYMENT=Path('/home/ad/SSD/qjw/traffic_vlm')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['baseline','fdta','camel'])
    parser.add_argument('video',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--imgsz',type=int,default=1280,help='CAMEL pose detector input size')
    args=parser.parse_args()
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=PROJECT,text=True).strip()
    if branch!='feat/jetson-idtracing-inference':
        parser.error(f'Expected development branch; found {branch}')
    output=args.output.resolve();video=args.video.resolve()
    if not video.is_file():parser.error('Video does not exist')
    if not output.is_relative_to(ROOT/'runs'):parser.error('Output must be inside experiment runs/')
    if output.exists() and any(output.iterdir()):parser.error('Output must be absent or empty')
    for path in ['tmp','baseline-engines','baseline-data','torch','huggingface','xdg','matplotlib','yolo-config']:
        (ROOT/'cache'/path).mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
        TMPDIR=str(ROOT/'cache/tmp'),TORCH_HOME=str(ROOT/'cache/torch'),HF_HOME=str(ROOT/'cache/huggingface'),
        XDG_CACHE_HOME=str(ROOT/'cache/xdg'),MPLCONFIGDIR=str(ROOT/'cache/matplotlib'),
        YOLO_CONFIG_DIR=str(ROOT/'cache/yolo-config'),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
        TRAFFIC_DATA_DIR=str(ROOT/'cache/baseline-data'),TRAFFIC_DB_PATH=str(ROOT/'cache/baseline-data/data.db'),
        VLM_ENABLED='0',NOTIFY_WEBHOOK_URL='',EMERGENCY_API_URL='')
    vendor=DEPLOYMENT/'work/traffic-vlm-jetson/.vendor'
    python=DEPLOYMENT/'.venv-traffic/bin/python'
    env['PYTHONPATH']=str(vendor)
    if args.model=='baseline':
        source=DEPLOYMENT/'runtime/data/engines/people-yolov8n.plan'
        target=ROOT/'cache/baseline-engines/people-yolov8n.plan'
        if not target.exists():os.link(source,target)
        env.update(IDENTITY_MODEL_DIR=str(DEPLOYMENT/'runtime/identity-development/assets'),
                   IDENTITY_DEPS_DIR=str(DEPLOYMENT/'runtime/identity-development/deps'),
                   IDENTITY_PEOPLE_MODEL=str(DEPLOYMENT/'work/traffic-vlm-jetson/models/people-yolov8n.onnx'),
                   TRAFFIC_TRT_ENGINE_DIR=str(ROOT/'cache/baseline-engines'))
        env['PYTHONPATH']=str(PROJECT/'src')+':'+str(vendor)
        env['LD_LIBRARY_PATH']='/usr/local/cuda-12.6/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu/nvidia:'+env.get('LD_LIBRARY_PATH','')
        command=[str(PROJECT/'src/scripts/analyze_identity.py'),str(video),'--output',str(output),
                 '--fps','30','--reid','x1_0','--no-describe']
    else:
        command=[str(ROOT/(args.model+'_runner.py')),str(video),'--output',str(output)]
        if args.model=='camel':command+=['--imgsz',str(args.imgsz)]
    return subprocess.run([str(python),'-u',*command],env=env,cwd=PROJECT,check=False).returncode


if __name__=='__main__':sys.exit(main())
