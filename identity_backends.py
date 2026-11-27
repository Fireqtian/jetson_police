"""Lightweight backend catalogue; importing it never initializes a GPU model."""
import os
from pathlib import Path

MODEL_NAMES = {'legacy': 'BoT-SORT + OSNet（原版）', 'fdta': 'FDTA', 'camel': 'CAMELTrack + KPR'}


def advanced_root():
    return Path(os.getenv('IDENTITY_ADVANCED_ROOT', str(Path(__file__).resolve().parent / 'experiments/identity_sota')))


def identity_model_root():
    return Path(os.getenv('IDENTITY_MODEL_DIR', str(Path(__file__).resolve().parent / 'models/identity')))


def native_available(model):
    root = advanced_root()
    model_root = identity_model_root()
    weights = {
        'fdta': [('FDTA-DanceTrack.pth', 789476548)],
        'camel': [('camel_bbox_app_kps_global.ckpt', 525749730),
                  ('kpr_dancetrack_sportsmot_posetrack21_occludedduke_market_split0.pth.tar', 743965624),
                  ('yolo11x-pose.pt', 118481010)],
    }
    if model not in weights:
        return False
    sources = ['FDTA'] if model == 'fdta' else ['CAMELTrack', 'KPR-camel']
    dependencies = ['accelerate', 'einops'] if model == 'fdta' else ['ultralytics', 'timm', 'tracklab', 'pytorch_lightning', 'transformers']
    return ((root / (model + '_runner.py')).is_file()
            and all((root / 'external' / name).is_dir() for name in sources)
            and all((root / 'deps' / name).is_dir() for name in dependencies)
            and all((model_root / name).is_file() and (model_root / name).stat().st_size == size
                    for name, size in weights[model]))
