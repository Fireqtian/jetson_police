"""Isolated BoT-SORT and MSMT17-trained OSNet adapters. No automatic downloads."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np


def activate_dependencies():
    path = os.getenv('IDENTITY_DEPS_DIR', str(Path(__file__).resolve().parent / 'experiments/identity_sota/deps'))
    if path and path not in sys.path:
        sys.path.append(path)


class ReID:
    def __init__(self, size='x0_5'):
        import torch
        from identity_vendor import osnet
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError('人物身份分析需要可用的 CUDA 环境')
        if size not in ('x0_5', 'x1_0'):
            raise ValueError('不支持的 ReID 模型')
        root = Path(os.environ.get('IDENTITY_MODEL_DIR', str(Path(__file__).resolve().parent / 'models/identity')))
        candidates = sorted(root.glob(f'osnet_{size}_msmt17_*.pth'))
        if len(candidates) != 1:
            raise RuntimeError(f'缺少唯一的 MSMT17 ReID 权重：{root}/osnet_{size}_msmt17_*.pth')
        self.path = candidates[0]
        self.model = getattr(osnet, 'osnet_' + size)(num_classes=1041, pretrained=False)
        state = torch.load(self.path, map_location='cpu', weights_only=True)
        state = state.get('state_dict', state)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        expected = self.model.state_dict()
        missing = [k for k in expected if not k.startswith('classifier.') and (k not in state or state[k].shape != expected[k].shape)]
        if missing:
            raise RuntimeError('ReID 权重与网络不兼容：' + ', '.join(missing[:5]))
        self.model.load_state_dict({k: v for k, v in state.items() if k in expected and v.shape == expected[k].shape}, strict=False)
        self.model.eval().cuda()
        self.mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def encode(self, frame, boxes):
        if not len(boxes):
            return np.empty((0, 512), dtype=np.float32)
        h, w = frame.shape[:2]
        crops = []
        for box in boxes:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                raise ValueError('人体裁剪区域为空')
            crops.append(cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256)), cv2.COLOR_BGR2RGB))
        output = []
        with self.torch.inference_mode():
            for start in range(0, len(crops), 32):
                tensor = self.torch.from_numpy(np.stack(crops[start:start + 32])).cuda().permute(0, 3, 1, 2).float() / 255
                features = self.model((tensor - self.mean) / self.std)
                output.append(self.torch.nn.functional.normalize(features, dim=1).cpu().numpy())
        return np.concatenate(output)


class PersonTracker:
    def __init__(self, fps, reid=True):
        activate_dependencies()
        from identity_vendor.trackers.bot_sort import BOTSORT
        from identity_vendor.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(track_high_thresh=.4, track_low_thresh=.1, new_track_thresh=.5,
                               track_buffer=30, match_thresh=.8, fuse_score=True,
                               proximity_thresh=.7, appearance_thresh=.2, with_reid=reid,
                               gmc_method='sparseOptFlow')
        class GuardedBOTSORT(BOTSORT):
            def get_dists(self, tracks, detections):
                from identity_vendor.trackers.utils.matching import embedding_distance
                costs = super().get_dists(tracks, detections)
                if len(tracks) and len(detections):
                    # Spatial overlap alone must not override a strong appearance contradiction.
                    appearance = embedding_distance(tracks, detections)
                    costs[appearance > .45] = 1.
                return costs
        self.tracker = (GuardedBOTSORT if reid else BYTETracker)(args, frame_rate=fps)
        self.encoder = SimpleNamespace(inference=lambda image, dets: self.features[dets[:, -1].astype(int)])
        if reid:
            self.tracker.encoder = self.encoder

    def update(self, frame, boxes, scores, features):
        self.features = features
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.uncertain_indices = set()
        if len(boxes) > 1:
            overlap = np.maximum(0, np.minimum(boxes[:, None, 2:], boxes[None, :, 2:]) - np.maximum(boxes[:, None, :2], boxes[None, :, :2])).prod(axis=2)
            area = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
            np.fill_diagonal(overlap, 0)
            self.uncertain_indices = set(np.where((overlap / np.maximum(area[:, None], 1)).max(axis=1) > .55)[0].tolist())
        # Mixed-person crops must not contaminate a track's appearance memory.
        saved = {t.track_id: t.smooth_feat.copy() for t in self.tracker.tracked_stracks + self.tracker.lost_stracks
                 if getattr(t, 'smooth_feat', None) is not None}
        scores = np.asarray(scores, dtype=float).copy()
        for i in self.uncertain_indices:
            scores[i] = min(scores[i], .3)
        xywh = boxes.copy()
        xywh[:, :2] = (boxes[:, :2] + boxes[:, 2:]) / 2
        xywh[:, 2:] -= boxes[:, :2]
        results = SimpleNamespace(xywh=xywh, conf=np.asarray(scores), cls=np.zeros(len(boxes)))
        output = self.tracker.update(results, frame)
        for track in self.tracker.tracked_stracks:
            if int(track.idx) in self.uncertain_indices and track.track_id in saved:
                track.smooth_feat = saved[track.track_id]
        return output
