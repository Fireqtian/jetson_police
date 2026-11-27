"""Conservative, offline KPR tracklet association with an auditable raw baseline."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Parameters:
    max_gap_seconds: float = 8.0
    max_appearance_distance: float = .22
    ambiguity_margin: float = .035
    appearance_split_distance: float = .45
    split_support_distance: float = .20
    min_bank_samples: int = 2
    max_crop_overlap: float = .40
    min_detection_score: float = .55
    min_crop_height: int = 32
    feature_interval_seconds: float = .40
    max_samples_per_identity: int = 64


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]
    last_frame = -1; last_time = -1.
    for row in rows:
        if row['frame'] <= last_frame or row['time'] <= last_time:
            raise ValueError('原始轨迹的帧号和时间戳须严格递增')
        if not math.isfinite(row['time']):
            raise ValueError('无效时间戳')
        last_frame, last_time = row['frame'], row['time']
        ids = [p['person_id'] for p in row['points']]
        if None in ids or len(ids) != len(set(ids)):
            raise ValueError('原生跟踪输出存在无编号或重复编号')
    if not rows:
        raise ValueError('没有可复核的轨迹')
    return rows


def feature_key(row, point):
    return (int(row.get('shot', 1)), str(point['person_id']), int(row['frame']))


def select_crops(rows, width, height, parameters=Parameters()):
    """Prefer independent, confident crops; never sample mixed-person occlusions."""
    candidates = defaultdict(list)
    for row in rows:
        boxes = np.asarray([p['box'] for p in row['points']], dtype=float).reshape(-1, 4)
        if not len(boxes):
            continue
        areas = np.maximum(0., boxes[:, 2:]-boxes[:, :2]).prod(axis=1)
        intersection = np.maximum(0., np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])-
                                  np.maximum(boxes[:, None, :2], boxes[None, :, :2])).prod(axis=2)
        np.fill_diagonal(intersection, 0.)
        contamination = (intersection/np.maximum(areas[:, None], 1e-9)).max(axis=1)
        for i, point in enumerate(row['points']):
            box = boxes[i]
            if (point['score'] < parameters.min_detection_score or contamination[i] > parameters.max_crop_overlap
                    or (box[3]-box[1])*height < parameters.min_crop_height or (box[2]-box[0])*width < 12):
                continue
            key = feature_key(row, point)
            quality = float(point['score']*(1-contamination[i])**2)
            candidates[key[:2]].append({'key': key, 'frame': row['frame'], 'time': row['time'],
                                        'box': point['box'], 'quality': quality})
    selected = []
    for _, values in sorted(candidates.items()):
        # Highest-quality crop in each time bin, plus the first and last clean views.
        bins = {}
        for item in values:
            bucket = int(item['time']/parameters.feature_interval_seconds)
            if bucket not in bins or bins[bucket]['quality'] < item['quality']:
                bins[bucket] = item
        unique = {item['frame']: item for item in [values[0], *bins.values(), values[-1]]}
        values = sorted(unique.values(), key=lambda x:x['frame'])
        if len(values) > parameters.max_samples_per_identity:
            indexes = np.linspace(0, len(values)-1, parameters.max_samples_per_identity).round().astype(int)
            values = [values[i] for i in sorted(set(indexes))]
        selected.extend(values)
    return sorted(selected, key=lambda x:(x['frame'], x['key']))


def part_distance(a, b):
    ea, va = a; eb, vb = b
    weights = np.minimum(va, vb).astype(float)
    valid = weights > .1
    if not valid.any():
        return math.inf
    ea = ea/np.maximum(np.linalg.norm(ea, axis=-1, keepdims=True), 1e-8)
    eb = eb/np.maximum(np.linalg.norm(eb, axis=-1, keepdims=True), 1e-8)
    distances = 1-np.clip(np.sum(ea*eb, axis=-1), -1, 1)
    return float(np.average(distances[valid], weights=weights[valid]))


def bank_distance(a, b, minimum=2):
    if min(len(a), len(b)) < minimum:
        return math.inf
    matrix = np.array([[part_distance(x, y) for y in b] for x in a])
    # Both galleries must agree; a single accidentally similar view is insufficient.
    left, right = np.min(matrix, axis=1), np.min(matrix, axis=0)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return math.inf
    return float((np.median(left)+np.median(right))/2)


def occlusion_spans(rows, threshold=.4):
    """Report mixed crops as review evidence, without inventing identity certainty."""
    spans = []; active = {}
    for row in rows:
        points = row['points']; mixed = set()
        for i, left in enumerate(points):
            a = np.asarray(left['box'])
            for right in points[i+1:]:
                b = np.asarray(right['box'])
                intersection = np.maximum(0., np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
                area = min(np.maximum(0., a[2:]-a[:2]).prod(), np.maximum(0., b[2:]-b[:2]).prod())
                if intersection/max(area, 1e-9) > threshold:
                    mixed.add(tuple(sorted((str(left['person_id']), str(right['person_id'])))))
        seen = {(int(row.get('shot', 1)), pair) for pair in mixed}
        for key in set(active)-seen:
            spans.append(active.pop(key))
        for key in seen:
            if key not in active:
                active[key] = {'shot':key[0], 'native_ids':list(key[1]), 'start':row['time'],
                               'end':row['time'], 'reason':'overlapping_person_boxes'}
            active[key]['end'] = row['time']
    spans.extend(active.values())
    return sorted(spans, key=lambda s:(s['start'], s['native_ids']))


def associate(rows, features, parameters=Parameters(), cancelled=lambda:False):
    """Optional global assignment. Preserve native continuity unless a supported appearance cut exists."""
    from scipy.optimize import linear_sum_assignment
    by_native = defaultdict(list)
    for row in rows:
        for point in row['points']:
            by_native[(int(row.get('shot', 1)), str(point['person_id']))].append((row, point))
    nodes = []; split_records = []
    deltas = np.diff([r['time'] for r in rows])
    period = float(np.median(deltas)) if len(deltas) else 1.
    visible_gap = max(.75, period*2.5)
    for identity, observations in sorted(by_native.items()):
        clean = [(r, p, features[feature_key(r, p)]) for r,p in observations if feature_key(r,p) in features]
        boundaries = []; history = []; pending = []
        for row, point, feature in clean:
            if len(history) >= 2 and min(part_distance(x[2], feature) for x in history) > parameters.appearance_split_distance:
                pending.append((row, point, feature))
                if len(pending) >= 2 and part_distance(pending[0][2], feature) < parameters.split_support_distance:
                    boundaries.append(pending[0][0]['frame'])
                    split_records.append({'shot':identity[0], 'native_id':identity[1],
                                          'frame':pending[0][0]['frame'], 'time':pending[0][0]['time'],
                                          'review_start':history[-1][0]['time'], 'reason':'supported_appearance_change'})
                    history = pending[-2:]; pending = []
            else:
                pending = []; history = (history+[(row, point, feature)])[-6:]
        epoch = 0; current = None
        for row, point in observations:
            while epoch < len(boundaries) and row['frame'] >= boundaries[epoch]:
                epoch += 1; current = None
            if current is None or row['time']-current['points'][-1][0]['time'] > visible_gap:
                current = {'index':len(nodes), 'identity':identity, 'epoch':epoch, 'points':[], 'bank':[]}
                nodes.append(current)
            current['points'].append((row, point))
            key = feature_key(row, point)
            if key in features:
                current['bank'].append(features[key])
    if len(nodes) > 2000:
        raise ValueError('复核轨迹段超过 2000，请分段分析')
    for node in nodes:
        node.update(start=node['points'][0][0]['time'], end=node['points'][-1][0]['time'])
    parent = list(range(len(nodes))); members = {i:[i] for i in parent}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a, b):
        a,b=find(a),find(b)
        if a != b:
            parent[b]=a;members[a]+=members.pop(b)
    # Native IDs already carry model evidence. Gaps alone must not invent new IDs.
    native_epochs = {}
    for node in nodes:
        key = (*node['identity'], node['epoch'])
        if key in native_epochs:union(native_epochs[key], node['index'])
        else:native_epochs[key]=node['index']
    group_banks = {i:[f for n in values for f in nodes[n]['bank']] for i,values in members.items()}
    distance_cache = {}
    def distance(a, b):
        key = tuple(sorted((a,b)))
        if key not in distance_cache:
            distance_cache[key] = bank_distance(group_banks[a], group_banks[b], parameters.min_bank_samples)
        return distance_cache[key]
    candidates = []
    for a in nodes:
        if cancelled():raise InterruptedError('身份复核已取消')
        ga=find(a['index'])
        for b in nodes:
            gb=find(b['index']);gap=b['start']-a['end']
            if ga==gb or a['identity'][0]!=b['identity'][0] or not 0 < gap <= parameters.max_gap_seconds:
                continue
            # Any simultaneous observations in these two identities prohibit merging.
            if any(max(nodes[x]['start'],nodes[y]['start']) <= min(nodes[x]['end'],nodes[y]['end'])
                   for x in members[ga] for y in members[gb]):continue
            appearance=distance(ga,gb)
            if appearance > parameters.max_appearance_distance:continue
            last=np.asarray(a['points'][-1][1]['box']);first=np.asarray(b['points'][0][1]['box'])
            height=max(.03,(last[3]-last[1]+first[3]-first[1])/2)
            motion=float(np.linalg.norm((last[:2]+last[2:]-first[:2]-first[2:])/2)/height)
            if motion>1.75+1.25*gap:continue
            gain=.6-appearance-.05*motion/(1.75+1.25*gap)-.015*gap/parameters.max_gap_seconds
            candidates.append({'from':a['index'],'to':b['index'],'ga':ga,'gb':gb,'gain':gain,
                               'appearance_distance':appearance,'gap_seconds':gap,'motion_distance_heights':motion})
    outgoing=defaultdict(dict);incoming=defaultdict(dict)
    for edge in candidates:
        outgoing[edge['ga']][edge['gb']]=edge['appearance_distance']
        incoming[edge['gb']][edge['ga']]=edge['appearance_distance']
    uncertain=[];allowed=[]
    for edge in candidates:
        margins=[]
        for pool,target in [(outgoing[edge['ga']],edge['gb']),(incoming[edge['gb']],edge['ga'])]:
            other=[v for k,v in pool.items() if k!=target]
            margins.append(min(other)-edge['appearance_distance'] if other else math.inf)
        if min(margins)<parameters.ambiguity_margin:
            uncertain.append({**edge,'reason':'competing_identity'});continue
        allowed.append(edge)
    accepted=[]
    if nodes and allowed:
        profit=np.full((len(nodes),len(nodes)*2),-1e6,dtype=float);profit[:,len(nodes):]=0
        lookup={}
        for edge in allowed:
            profit[edge['from'],edge['to']]=edge['gain'];lookup[(edge['from'],edge['to'])]=edge
        rr,cc=linear_sum_assignment(-profit)
        chosen=[lookup[(i,j)] for i,j in zip(rr,cc) if (i,j) in lookup and profit[i,j]>0]
        for edge in sorted(chosen,key=lambda x:-x['gain']):
            a,b=find(edge['from']),find(edge['to'])
            if a==b:continue
            if any(max(nodes[x]['start'],nodes[y]['start']) <= min(nodes[x]['end'],nodes[y]['end'])
                   for x in members[a] for y in members[b]):
                uncertain.append({**edge,'reason':'transitive_time_conflict'});continue
            combined_a=[f for n in members[a] for f in nodes[n]['bank']]
            combined_b=[f for n in members[b] for f in nodes[n]['bank']]
            if bank_distance(combined_a,combined_b,parameters.min_bank_samples)>parameters.max_appearance_distance:
                uncertain.append({**edge,'reason':'transitive_appearance_conflict'});continue
            union(a,b);accepted.append({**edge,'reason':'global_appearance_time_motion_agreement'})
    groups=sorted(members.values(),key=lambda values:min((nodes[n]['start'],nodes[n]['index']) for n in values))
    output_ids={n:f'P{number:03d}' for number,values in enumerate(groups,1) for n in values}
    assignments={feature_key(r,p):output_ids[node['index']] for node in nodes for r,p in node['points']}
    refined=[]
    for row in rows:
        points=[{**p,'person_id':assignments[feature_key(row,p)],'source_native_id':p['person_id']} for p in row['points']]
        if len({p['person_id'] for p in points})!=len(points):raise ValueError('复核产生同帧重复身份')
        refined.append({**row,'points':points})
    def audit(edge):
        return {k:round(v,6) if isinstance(v,float) else v for k,v in edge.items() if k not in ('ga','gb','gain')}
    report={'method':'kpr_global_tracklet_assignment_v1','parameters':parameters.__dict__,
            'raw_identities':len(by_native),'final_identities':len(groups),'tracklet_nodes':len(nodes),
            'accepted_links':len(accepted),'appearance_splits':len(split_records),'uncertain_links':len(uncertain),
            'links':[audit(e) for e in accepted],'uncertain':[audit(e) for e in uncertain],
            'splits':split_records,'review_spans':occlusion_spans(rows, parameters.max_crop_overlap),
            'feature_observations':len(features),
            'nodes':[{'index':n['index'],'shot':n['identity'][0],'native_id':n['identity'][1],
                      'epoch':n['epoch'],'start':n['start'],'end':n['end'],'features':len(n['bank']),
                      'final_id':output_ids[n['index']]} for n in nodes],
            'note':'Association evidence is not a calibrated identity probability. Raw detections and short IDs are retained.'}
    return refined,report
