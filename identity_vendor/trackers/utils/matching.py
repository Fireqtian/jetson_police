# Adapted from Ultralytics v8.3.0, AGPL-3.0; see provenance.json.
# Axis-aligned boxes only. SciPy replaces LAP with explicit unmatched costs.
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def linear_assignment(cost_matrix, thresh, use_lap=False):
    n, m = cost_matrix.shape
    if not n or not m:
        return np.empty((0, 2), dtype=int), tuple(range(n)), tuple(range(m))
    costs = np.full((n + m, n + m), 1e6, dtype=float)
    valid = np.isfinite(cost_matrix) & (cost_matrix <= thresh)
    costs[:n, :m] = np.where(valid, cost_matrix, 1e6)
    costs[np.arange(n), m + np.arange(n)] = thresh / 2 + 1e-6
    costs[n + np.arange(m), np.arange(m)] = thresh / 2 + 1e-6
    costs[n:, m:] = 0
    rows, cols = linear_sum_assignment(costs)
    matches = np.array([(r, c) for r, c in zip(rows, cols) if r < n and c < m and valid[r, c]], dtype=int).reshape(-1, 2)
    return matches, tuple(sorted(set(range(n)) - set(matches[:, 0]))), tuple(sorted(set(range(m)) - set(matches[:, 1])))


def iou_distance(atracks, btracks):
    def boxes(tracks):
        return np.asarray([t if isinstance(t, np.ndarray) else t.xyxy for t in tracks], dtype=float).reshape(-1, 4)
    a, b = boxes(atracks), boxes(btracks)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
    area_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(axis=1)
    return 1 - intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-9)


def embedding_distance(tracks, detections, metric='cosine'):
    if not tracks or not detections:
        return np.zeros((len(tracks), len(detections)), dtype=float)
    return np.maximum(0, cdist(np.asarray([t.smooth_feat for t in tracks]), np.asarray([t.curr_feat for t in detections]), metric))


def fuse_score(cost_matrix, detections):
    return 1 - (1 - cost_matrix) * np.asarray([d.score for d in detections])[None, :]
