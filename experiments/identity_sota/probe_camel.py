"""Check official CAMEL/KPR imports and checkpoints in isolated Jetson paths."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
for key,rel in [('YOLO_CONFIG_DIR','yolo-config'),('MPLCONFIGDIR','matplotlib'),('TORCH_HOME','torch'),
                ('HF_HOME','huggingface'),('XDG_CACHE_HOME','xdg'),('WANDB_DIR','wandb')]:
    path=ROOT/'cache'/rel;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
os.environ.update(WANDB_MODE='disabled',MPLBACKEND='Agg',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
sys.path[:0]=[str(ROOT/'deps'),str(ROOT/'external/KPR-camel'),str(ROOT/'external/CAMELTrack'),
              '/home/ad/SSD/qjw/traffic_vlm/runtime/identity-development/deps']
sys.path.append('/home/ad/SSD/qjw/.venv/lib/python3.10/site-packages')


def main():
    print('IMPORT_TORCH',flush=True)
    import torch
    print(torch.__version__,flush=True)
    print('IMPORT_ULTRALYTICS',flush=True)
    from ultralytics import YOLO
    print('IMPORT_KPR',flush=True)
    import torchreid
    from torchreid.scripts.builder import build_config,build_model
    print('IMPORT_CAMEL',flush=True)
    import cameltrack
    print('CHECKPOINTS',flush=True)
    # Official checkpoints contain their original yacs/OmegaConf configurations.
    for name in ['camel_bbox_app_kps_global.ckpt','kpr_dancetrack_sportsmot_posetrack21_occludedduke_market_split0.pth.tar']:
        data=torch.load(ROOT/'cache'/name,map_location='cpu',weights_only=False)
        print(name,list(data),flush=True)
        if 'hyper_parameters' in data:print(data['hyper_parameters'],flush=True)
        if 'config' in data:print('KPR',data['config'].model.name,data['config'].model.kpr.backbone,flush=True)


if __name__=='__main__':main()
