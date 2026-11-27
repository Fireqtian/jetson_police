#!/usr/bin/env python3
"""Run the bundled BoT-SORT + OSNet identity pipeline on one local video."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from identity_pipeline import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-fps', type=float, default=8)
    parser.add_argument('--reid-model', choices=['x0_5', 'x1_0'], default='x1_0')
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error('Video does not exist')
    options = {
        'tracking_model': 'legacy', 'describe': False,
        'sample_fps': args.sample_fps, 'reid_model': args.reid_model,
    }

    def update(**state):
        print(json.dumps(state, ensure_ascii=False), flush=True)

    analyze(args.video.resolve(), args.output.resolve(), options, update, lambda: False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
