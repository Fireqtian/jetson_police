"""Create a filtered derivative of a completed job without rerunning inference."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import time

from identity_pipeline import check_cancel, finalize, write_json


def plan_cleanup(result, min_observations=1, excluded_ids=()):
    if type(min_observations) is not int or not 1 <= min_observations <= 10000:
        raise ValueError('最少观测帧数须为 1–10000 的整数')
    known = {p['id'] for p in result['persons']}
    manual = set(excluded_ids)
    if not manual <= known:
        raise ValueError('包含不属于当前结果的人物编号')
    removed = [p['id'] for p in result['persons']
               if p['id'] in manual or p['observations'] < min_observations]
    return {'min_observations': min_observations, 'excluded_ids': sorted(manual),
            'removed_ids': removed}


def clean(source, directory, options, update, cancelled, parent_directory, cleanup):
    began = time.monotonic()
    source, directory, parent_directory = Path(source), Path(directory), Path(parent_directory)
    parent = json.loads((parent_directory/'result.json').read_text(encoding='utf-8'))
    plan = plan_cleanup(parent, cleanup['min_observations'], cleanup['excluded_ids'])
    if plan['removed_ids'] != cleanup['removed_ids']:
        raise ValueError('原结果已变化，请重新选择清理范围')
    removed = set(plan['removed_ids'])
    people = deepcopy([p for p in parent['persons'] if p['id'] not in removed])
    person_by_id = {p['id']: p for p in people}
    desired_frames = {p['id']: {e['frame'] for e in p['evidence']} for p in people}
    evidence = {p['id']: [] for p in people}
    segments = {}; mapping = {}; unassigned = processed = 0
    timeline = {}
    with (parent_directory/'timeline.csv').open(encoding='utf-8-sig') as file:
        timeline = {int(row['tracklet']): row for row in csv.DictReader(file)}
    update(stage='cleaning', progress=5)
    previous_frame = -1
    with (parent_directory/'tracks.jsonl').open(encoding='utf-8') as original, (directory/'observations.jsonl').open('w', encoding='utf-8') as filtered:
        for line in original:
            check_cancel(cancelled)
            row = json.loads(line)
            if row['frame'] <= previous_frame:
                raise ValueError('原轨迹帧顺序无效')
            previous_frame = row['frame']
            points = []
            for point in row['points']:
                pid = point['person_id']
                if pid in removed:
                    continue
                if pid is not None and pid not in person_by_id:
                    raise ValueError('原轨迹包含报告中不存在的编号')
                key = point.get('tracklet')
                if pid is not None and key is None:
                    raise ValueError('原轨迹缺少分段编号')
                if key is not None:
                    if key in mapping and mapping[key] != pid:
                        raise ValueError('同一轨迹段包含冲突身份')
                    mapping[key] = pid
                    if key not in segments:
                        meta = timeline.get(key, {})
                        segments[key] = {'key': key, 'shot': int(meta.get('shot', point.get('shot', 1))),
                                         'split_reason': meta.get('split_reason', 'filtered_original'), 'points': []}
                    segments[key]['points'].append(point)
                if pid is None:
                    unassigned += 1
                elif row['frame'] in desired_frames[pid]:
                    evidence[pid].append(point)
                points.append(point)
            filtered.write(json.dumps({**row, 'points': points})+'\n')
            processed += 1
    if processed != parent['sampled_frames']:
        raise ValueError('原轨迹帧数与报告不一致')
    for person in people:
        if {p['frame'] for p in evidence[person['id']]} != desired_frames[person['id']]:
            raise ValueError('原结果的证据帧与轨迹不一致')
        person['evidence_points'] = sorted(evidence[person['id']], key=lambda p: p['frame'])
    items = [SimpleNamespace(**value, start=value['points'][0]['time'], end=value['points'][-1]['time'])
             for _, value in sorted(segments.items())]
    keep = set(segments)
    decisions = [d for d in parent['links'] if d['from'] in keep and d['to'] in keep]
    uncertain = [d for d in parent['uncertain_links'] if d['from'] in keep and d['to'] in keep]
    info = {**plan, 'source_job_id': cleanup['source_job_id'], 'original_person_count': len(parent['persons'])}
    warnings = [f'已从此结果中排除 {len(removed)} 个编号；原始结果保留。']
    weak = sum(p['observations'] < 3 for p in people)
    if weak:
        warnings.append(f'剩余 {weak} 个编号仅有 1–2 次观测，可继续复核。')
    original = parent['source']
    result = finalize(source, directory, {**options, 'describe': False}, update, cancelled,
                      fps=original['fps'], frame_index=original['frames'], width=original['width'],
                      height=original['height'], sample_fps=parent['sample_fps'], processed=processed,
                      shot=parent['shots'], items=items, mapping=mapping, people=people,
                      decisions=decisions, uncertain=uncertain, unassigned=unassigned,
                      began=began, warnings=warnings)
    result['cleanup'] = info
    # Existing descriptions refer to the same retained IDs and evidence frames.
    result['description_source_job_id'] = cleanup['source_job_id']
    check_cancel(cancelled)
    write_json(directory/'result.json', result)
    return result
