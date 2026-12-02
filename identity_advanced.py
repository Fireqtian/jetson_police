"""Run neural trackers in isolated processes and preserve their native identities."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import video
import vst

from identity_backends import advanced_root, MODEL_NAMES, native_available
from identity_pipeline import check_cancel, finalize


@dataclass
class NativeSegment:
    key: int
    shot: int
    points: list
    split_reason: str = 'native_tracker'

    @property
    def start(self):
        return self.points[0]['time']

    @property
    def end(self):
        return self.points[-1]['time']


def import_native_tracks(path, directory, expected_frames, cancelled, allow_unconfirmed=False):
    """Import visible intervals and preserve explicitly tentative boxes as ID?."""
    identities = {}
    segments = []
    active = {}
    people = []
    mapping = {}
    processed = shots = 0
    previous_frame = -1
    last_seen = {}
    with path.open(encoding='utf-8') as source, (directory / 'observations.jsonl').open('w', encoding='utf-8') as output:
        for line in source:
            check_cancel(cancelled)
            row = json.loads(line)
            if processed and row['frame'] <= previous_frame:
                raise ValueError('模型输出帧顺序错误')
            previous_frame = row['frame']
            shot = int(row.get('shot', 1)); shots = max(shots, shot)
            points = []; seen = set()
            for raw in row['points']:
                native = raw['person_id']
                if native is None and not allow_unconfirmed:
                    raise ValueError('新模型返回了无编号观测')
                key = (shot, native)
                if native is not None and key in seen:
                    raise ValueError('同帧同一人物编号出现多次')
                seen.add(key)
                box = np.array(raw['box'], dtype=float)
                score = float(raw['score'])
                if (box.shape != (4,) or not np.isfinite(box).all() or not math.isfinite(score)
                        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
                    raise ValueError('模型返回无效人体框或置信度')
                if native is None:
                    points.append({'frame':row['frame'], 'time':round(row['time'],6),
                        'box':box.tolist(), 'score':score, 'native_id':None, 'shot':shot,
                        'tracklet':None, 'candidate_id':raw.get('candidate_id'),
                        'source_native_id':raw.get('source_native_id'), 'identity_status':'tentative'})
                    continue
                if key not in identities:
                    pid = f'P{len(people)+1:03d}'
                    identities[key] = len(people)
                    people.append({'id': pid, 'native_id': native, 'shot': shot,
                                   'tracklets': [], 'all_points': [], 'analysis': {'status': 'not_requested'}})
                person = people[identities[key]]
                point = {'frame': row['frame'], 'time': round(row['time'], 6),
                         'box': box.tolist(), 'score': score, 'native_id': native, 'shot': shot}
                previous = active.get(key)
                if previous is None or last_seen.get(key) != processed-1:
                    previous = NativeSegment(len(segments)+1, shot, [])
                    segments.append(previous); active[key] = previous
                    mapping[previous.key] = person['id']; person['tracklets'].append(previous.key)
                previous.points.append(point); person['all_points'].append(point)
                last_seen[key] = processed
                point['source_native_id'] = raw.get('source_native_id', native)
                points.append({**point, 'tracklet': previous.key})
            output.write(json.dumps({'frame': row['frame'], 'time': round(row['time'], 6), 'points': points})+'\n')
            processed += 1
    if not processed or processed != expected_frames:
        raise RuntimeError(f'模型输出帧数不完整：{processed}/{expected_frames}')
    for person in people:
        observations = person.pop('all_points')
        person.update(start=observations[0]['time'], end=observations[-1]['time'],
                      observations=len(observations), weak_track=len(observations)<3,
                      source_native_ids=sorted({p['source_native_id'] for p in observations}),
                      intervals=[{'start': segments[k-1].start, 'end': segments[k-1].end, 'tracklet': k}
                                 for k in person['tracklets']],
                      evidence_points=[observations[i] for i in sorted(set(np.linspace(
                          0, len(observations)-1, min(3, len(observations))).round().astype(int)))])
    return segments, mapping, people, processed, shots


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait(); return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait()


def run_refinement(source, directory, update, cancelled):
    root = advanced_root()
    project = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
               IDENTITY_MODEL_DIR=str(Path(os.getenv('IDENTITY_MODEL_DIR', project/'models/identity'))),
               PYTHONPATH=os.pathsep.join([str(project), str(root/'deps'), env.get('PYTHONPATH','')]))
    command = [sys.executable, '-u', str(root/'kpr_refine.py'), str(source),
               '--tracks', str(directory/'raw-tracks.jsonl'), '--output', str(directory/'refined-tracks.jsonl'),
               '--features', str(directory/'kpr-features.npz')]
    log_path = directory/'refinement.log'
    with log_path.open('wb') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True)
        try:
            pending = ''
            with log_path.open(encoding='utf-8', errors='replace') as reader:
                while True:
                    check_cancel(cancelled)
                    pending += reader.read()
                    lines = pending.split('\n'); pending = lines.pop()
                    for line in lines:
                        try:value = json.loads(line)
                        except ValueError:continue
                        if isinstance(value, dict) and value.get('stage') in ('reid','refining'):
                            update(stage=value['stage'], progress=61 if value['stage']=='reid' else 63)
                    if process.poll() is not None:break
                    time.sleep(.1)
            if process.returncode:
                raise RuntimeError('离线外观复核失败：'+log_path.read_text(encoding='utf-8',errors='replace')[-800:])
        finally:stop_process(process)
    return json.loads((directory/'refinement.json').read_text(encoding='utf-8'))


def run_tracker(model, source, directory, total_frames, update, cancelled, sample_fps):
    root = advanced_root()
    project = Path(__file__).resolve().parent
    output = directory / 'native-output'
    env = os.environ.copy()
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
               IDENTITY_MODEL_DIR=str(Path(os.getenv('IDENTITY_MODEL_DIR', project / 'models/identity'))),
               IDENTITY_DEPS_DIR=str(root / 'deps'),
               PYTHONPATH=os.pathsep.join([str(project), str(root / 'deps'), os.environ.get('PYTHONPATH', '')]).rstrip(os.pathsep))
    for key, name in [('TORCH_HOME', 'torch'), ('HF_HOME', 'huggingface'), ('XDG_CACHE_HOME', 'xdg'),
                      ('MPLCONFIGDIR', 'matplotlib'), ('YOLO_CONFIG_DIR', 'yolo-config')]:
        cache = root / 'cache' / name; cache.mkdir(parents=True, exist_ok=True); env[key] = str(cache)
    log_path = directory / 'tracking.log'
    with log_path.open('wb') as log:
        process = subprocess.Popen([sys.executable, '-u', str(root / (model+'_runner.py')), str(source),
                                    '--output', str(output), '--tracks-only', '--reset-on-cut',
                                    '--sample-fps', str(sample_fps)],
                                   cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True)
        try:
            pending = ''
            with log_path.open(encoding='utf-8', errors='replace') as reader:
                while True:
                    check_cancel(cancelled)
                    pending += reader.read()
                    lines = pending.split('\n'); pending = lines.pop()
                    for line in lines:
                        try:
                            progress = json.loads(line)
                        except (ValueError, TypeError):
                            continue
                        if isinstance(progress, dict) and progress.get('stage') == 'tracking':
                            frame = int(progress['frame'])
                            update(stage='tracking', progress=min(60, round(frame/max(1,total_frames)*60)), sampled_frames=frame)
                    if process.poll() is not None:
                        break
                    time.sleep(.1)
            if process.returncode:
                tail = log_path.read_text(encoding='utf-8', errors='replace')[-800:]
                raise RuntimeError(f'{MODEL_NAMES[model]} 推理失败：{tail}')
        finally:
            stop_process(process)
    return output


def analyze(source, directory, options, update, cancelled):
    began = time.monotonic()
    model = options.get('tracking_model')
    if model not in ('fdta', 'camel'):
        raise ValueError('不支持的跟踪模型')
    if not native_available(model):
        raise RuntimeError(MODEL_NAMES[model]+' 的权重或隔离依赖尚未准备完成')
    source = vst.resolve_stream_uri(str(source))
    if not video.is_stream_path(source):
        source = Path(source).resolve()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    import shutil
    if not shutil.which('ffmpeg'):
        raise RuntimeError('缺少 ffmpeg')
    capture = video.open_capture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError('无法打开录像')
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(capture.get(3)), int(capture.get(4))
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError('录像帧率无效')
    finally:
        capture.release()
    check_cancel(cancelled)
    from identity_time import effective_fps
    sample_fps = options.get('sample_fps', 8)
    output_fps = effective_fps(fps, sample_fps)
    total_samples = math.ceil(count * output_fps / fps) if count > 0 else 0
    model_began = time.monotonic()
    output = run_tracker(model, source, directory, total_samples, update, cancelled, sample_fps)
    model_seconds = time.monotonic()-model_began
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    frames = int(summary['frames'])
    expected = total_samples if count > 0 else frames
    if count > 0 and frames < expected - max(3, int(output_fps*.5)):
        raise RuntimeError(f'录像提前解码结束：{frames}/{expected} 个采样帧')
    update(stage='linking', progress=62)
    import shutil
    shutil.copyfile(output/'tracks.jsonl', directory/'raw-tracks.jsonl')
    refinement = None; refinement_seconds = 0.
    tracks_path = output/'tracks.jsonl'
    if options.get('refine_identity', False):
        refinement_began = time.monotonic()
        refinement = run_refinement(source, directory, update, cancelled)
        refinement_seconds = time.monotonic()-refinement_began
        tracks_path = directory/'refined-tracks.jsonl'
    from identity_lifecycle import confirm
    from identity_refinement import load_rows
    confirmation_began=time.monotonic()
    update(stage='confirming',progress=64)
    try:
        confirmed_rows,lifecycle=confirm(load_rows(tracks_path),cancelled=cancelled)
    except InterruptedError:
        check_cancel(cancelled);raise
    tracks_path=directory/'confirmed-tracks.jsonl'
    with tracks_path.open('w',encoding='utf-8') as file:
        for row in confirmed_rows:
            check_cancel(cancelled);file.write(json.dumps(row)+'\n')
    from identity_pipeline import write_json
    lifecycle['recovered_observations']=summary.get('recovered_observations',0)
    write_json(directory/'lifecycle.json',lifecycle)
    confirmation_seconds=time.monotonic()-confirmation_began
    items, mapping, people, processed, shots = import_native_tracks(tracks_path, directory, frames, cancelled,allow_unconfirmed=True)
    weak = sum(p['weak_track'] for p in people)
    warnings = [f'{weak} 个人物编号仅有 1–2 次观测，可能为瞬时误检，请结合视频复核。'] if weak else []
    if lifecycle['tentative_identities']:
        warnings.append(f'{lifecycle["tentative_identities"]} 段候选轨迹尚未通过身份确认，保留为 ID?，未生成人物行为解释。')
    result = finalize(source, directory, options, update, cancelled,
                    fps=fps, frame_index=count, width=width, height=height, sample_fps=output_fps,
                    processed=processed, shot=shots, items=items, mapping=mapping, people=people,
                    decisions=[], uncertain=[], unassigned=lifecycle['unassigned_observations'], began=began, warnings=warnings)
    result['sampling'] = {'requested_fps':sample_fps, 'effective_fps':output_fps, 'source_fps':fps}
    result.setdefault('timings',{}).update(model_seconds=round(model_seconds,3),
        refinement_seconds=round(refinement_seconds,3),confirmation_seconds=round(confirmation_seconds,3),
        total_seconds=round(time.monotonic()-began,3))
    result['lifecycle']=lifecycle
    result['artifacts'].append('raw-tracks.jsonl')
    result['artifacts'].append('lifecycle.json')
    if (output/'recovery.json').exists():
        shutil.copyfile(output/'recovery.json',directory/'recovery.json')
        result['artifacts'].append('recovery.json')
    if refinement is not None:
        result['refinement'] = refinement
        result['artifacts'].append('refinement.json')
    from identity_pipeline import write_json
    write_json(directory/'result.json', result)
    return result
