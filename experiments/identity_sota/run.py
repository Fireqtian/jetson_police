#!/usr/bin/env python3
"""Run one identity model using only files contained in this project."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
MODEL_ROOT = PROJECT / 'models/identity'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['baseline', 'fdta', 'camel'])
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=1280, help='CAMEL pose detector input size')
    args = parser.parse_args()
    video = args.video.resolve()
    output = args.output.resolve()
    if not video.is_file():
        parser.error('Video does not exist')
    if not output.is_relative_to(ROOT / 'runs'):
        parser.error('Output must be inside experiments/identity_sota/runs/')
    if output.exists() and any(output.iterdir()):
        parser.error('Output must be absent or empty')

    for name in ('tmp', 'torch', 'huggingface', 'xdg', 'matplotlib', 'yolo-config', 'wandb'):
        (ROOT / 'cache' / name).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        TMPDIR=str(ROOT / 'cache/tmp'), TORCH_HOME=str(ROOT / 'cache/torch'),
        HF_HOME=str(ROOT / 'cache/huggingface'), XDG_CACHE_HOME=str(ROOT / 'cache/xdg'),
        MPLCONFIGDIR=str(ROOT / 'cache/matplotlib'), YOLO_CONFIG_DIR=str(ROOT / 'cache/yolo-config'),
        HF_HUB_OFFLINE='1', WANDB_MODE='disabled', IDENTITY_MODEL_DIR=str(MODEL_ROOT),
        IDENTITY_DEPS_DIR=str(ROOT / 'deps'), IDENTITY_PEOPLE_MODEL=str(PROJECT / 'models/people-yolov8n.onnx'),
        TRAFFIC_TRT_ENGINE_DIR=str(MODEL_ROOT),
        TRAFFIC_DATA_DIR=str(ROOT / 'cache/baseline-data'),
        TRAFFIC_DB_PATH=str(ROOT / 'cache/baseline-data/data.db'), VLM_ENABLED='0',
    )
    env['PYTHONPATH'] = os.pathsep.join(
        path for path in (str(PROJECT), str(ROOT / 'deps'), env.get('PYTHONPATH', '')) if path
    )
    python = os.environ.get('TRAFFIC_PYTHON') or sys.executable
    if args.model == 'baseline':
        command = [python, '-u', str(ROOT / 'legacy_runner.py'), str(video), '--output', str(output)]
    else:
        command = [python, '-u', str(ROOT / (args.model + '_runner.py')), str(video), '--output', str(output)]
        if args.model == 'camel':
            command += ['--imgsz', str(args.imgsz)]
    return subprocess.run(command, env=env, cwd=PROJECT, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
