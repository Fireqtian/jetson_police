"""Conservative offline tracklet linking. IDs are scoped to one video, never names."""
from dataclasses import dataclass, field
import math

import numpy as np


def normalized(value):
    value = np.asarray(value, dtype=np.float32)
    norm = np.linalg.norm(value)
    if not np.isfinite(value).all() or norm < 1e-8:
        raise ValueError('Invalid ReID feature')
    return value / norm


@dataclass
class Tracklet:
    key: int
    tracker_id: int
    shot: int
    points: list = field(default_factory=list)
    gallery: list = field(default_factory=list)
    feature_sum: object = None
    anchor_sum: object = None
    split_reason: str = 'new_track'

    @property
    def start(self):
        return self.points[0]['time']

    @property
    def end(self):
        return self.points[-1]['time']

    def add(self, point, feature):
        feature = normalized(feature)
        self.feature_sum = feature.copy() if self.feature_sum is None else self.feature_sum + feature
        if len(self.points) < 3:
            self.anchor_sum = feature.copy() if self.anchor_sum is None else self.anchor_sum + feature
        self.points.append(point)
        if len(self.gallery) < 8:
            self.gallery.append(feature)
        else:
            self.gallery[(len(self.points) // 5) % 8] = feature


class Collector:
    def __init__(self, max_gap=.75, split_distance=.45):
        self.items = []
        self.active = {}
        self.max_gap = max_gap
        self.split_distance = split_distance

    def add(self, tracker_id, shot, point, feature):
        feature = normalized(feature)
        old = self.active.get((shot, tracker_id))
        reason = 'new_track'
        if old is not None:
            if point['time'] - old.end > self.max_gap:
                reason = 'observation_gap'
            elif len(old.points) >= 3 and 1 - np.dot(normalized(old.anchor_sum), feature) > self.split_distance:
                reason = 'appearance_discontinuity'
            else:
                old.add(point, feature)
                return old.key
        item = Tracklet(len(self.items) + 1, tracker_id, shot, split_reason=reason)
        item.add(point, feature)
        self.items.append(item)
        self.active[(shot, tracker_id)] = item
        return item.key


def _edge(a, b, max_gap, appearance_limit):
    gap = b.start - a.end
    if a.shot != b.shot or not 0 < gap <= max_gap or min(len(a.points), len(b.points)) < 3:
        return None
    # Both tracklet averages and multi-crop evidence must agree.
    appearance = float(1 - np.dot(normalized(a.feature_sum), normalized(b.feature_sum)))
    pairwise = 1 - np.asarray(a.gallery) @ np.asarray(b.gallery).T
    support = float(np.mean(np.sort(pairwise.ravel())[:min(3, pairwise.size)]))
    appearance = max(appearance, support)
    if appearance > appearance_limit:
        return None
    last, first = np.array(a.points[-1]['box']), np.array(b.points[0]['box'])
    center_a = (last[:2] + last[2:]) / 2
    center_b = (first[:2] + first[2:]) / 2
    height = max(.02, (last[3] - last[1] + first[3] - first[1]) / 2)
    distance = float(np.linalg.norm(center_a - center_b) / height)
    allowance = 1.5 + 1.5 * gap
    if distance > allowance or max(last[3]-last[1], first[3]-first[1]) / max(.01, min(last[3]-last[1], first[3]-first[1])) > 3:
        return None
    return {'from': a.key, 'to': b.key, 'gap_seconds': round(gap, 3),
            'appearance_distance': round(appearance, 5), 'motion_distance_heights': round(distance, 3),
            'cost': .75 * appearance / appearance_limit + .25 * distance / allowance}


def link_tracklets(items, max_gap=10., appearance_limit=.22, margin=.08):
    """Link only unambiguous, disjoint, temporally ordered tracklets in one shot."""
    from identity_models import activate_dependencies
    activate_dependencies()
    from identity_vendor.trackers.utils.matching import linear_assignment
    n = len(items)
    if n > 2000:
        raise ValueError('短轨迹超过 2000 段，请将长录像分段后分析')
    costs = np.full((n, n), np.inf)
    edges = {}
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            edge = _edge(a, b, max_gap, appearance_limit)
            if edge is not None:
                costs[i, j] = edge['cost']
                edges[(i, j)] = edge
    allowed = costs.copy()
    uncertain = []
    for (i, j), edge in edges.items():
        row = np.sort(costs[i, np.isfinite(costs[i])])
        col = np.sort(costs[np.isfinite(costs[:, j]), j])
        ambiguous = (len(row) > 1 and row[1] - row[0] < margin) or (len(col) > 1 and col[1] - col[0] < margin)
        if ambiguous:
            allowed[i, j] = np.inf
            if len(uncertain) < 200:
                uncertain.append({**edge, 'reason': 'appearance_or_motion_ambiguous'})
    matches, _, _ = linear_assignment(allowed, .95)
    parent = list(range(n))
    members = {i: [i] for i in range(n)}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    decisions = []
    for i, j in sorted(matches, key=lambda pair: allowed[tuple(pair)]):
        ri, rj = root(i), root(j)
        if ri == rj:
            continue
        # A chain must never assign overlapping observations to the same identity.
        if any(max(items[a].start, items[b].start) <= min(items[a].end, items[b].end)
               for a in members[ri] for b in members[rj]):
            uncertain.append({**edges[(i, j)], 'reason': 'overlapping_identity_conflict'})
            continue
        parent[rj] = ri
        members[ri] += members.pop(rj)
        decisions.append({**edges[(i, j)], 'reason': 'appearance_and_spatiotemporal_agreement'})
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(root(i), []).append(item)
    ordered = sorted(groups.values(), key=lambda group: (min(t.start for t in group), min(t.key for t in group)))
    mapping, people = {}, []
    for group in ordered:
        if sum(len(item.points) for item in group) < 3:
            for item in group:
                mapping[item.key] = None
            continue
        index = len(people) + 1
        pid = f'P{index:03d}'
        for item in group:
            mapping[item.key] = pid
        points = sorted((p for t in group for p in t.points), key=lambda p: p['frame'])
        people.append({'id': pid, 'tracklets': sorted(t.key for t in group),
                       'start': points[0]['time'], 'end': points[-1]['time'], 'observations': len(points),
                       'intervals': [{'start': t.start, 'end': t.end, 'tracklet': t.key} for t in sorted(group, key=lambda t: t.start)],
                       'weak_track': len(points) < 3,
                       'evidence_points': [points[i] for i in sorted(set(np.linspace(0, len(points)-1, min(3, len(points))).round().astype(int)))],
                       'analysis': {'status': 'not_requested'}})
    return mapping, people, decisions, uncertain
