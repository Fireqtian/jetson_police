import base64
from concurrent.futures import Future
from collections import deque
import itertools
import json
import math
import os
import queue
from pathlib import Path
import threading
import time
import uuid

import config
import cv2
import numpy as np

from local_vlm import VLMBusy


def _iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _small(frame, edge=640):
    h, w = frame.shape[:2]
    scale = min(1., edge/max(h, w))
    return cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)


def person_zoom_regions(people, frame_shape, max_views=6, max_scale=4.):
    """Crops around people (pixel xyxy) for a second, upscaled knife pass: knives are hand-held, so zooming the
    person area gives small blades more pixels. Tall people are split into overlapping upper/lower crops so each
    crop is magnified about 1.7x or more; very close people are skipped because native tiles already cover them."""
    h, w = frame_shape[:2]
    need = 640 / max(1., max_scale)
    regions = []
    for x1, y1, x2, y2 in sorted(people, key=lambda b: -(b[2]-b[0])*(b[3]-b[1])):
        bw, bh = (x2-x1)*1.7, (y2-y1)*1.35
        long_side = max(bw, bh)
        if long_side > 900:
            continue
        cx, cy = (x1+x2)/2, (y1+y2)/2
        if long_side <= 320:
            bw, bh = max(bw, need), max(bh, need)
            crops = [(cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2)]
        elif bh >= bw:
            top, part = cy-bh/2, bh*.6
            crops = [(cx-bw/2, top, cx+bw/2, top+part), (cx-bw/2, top+bh-part, cx+bw/2, top+bh)]
        else:
            left, part = cx-bw/2, bw*.6
            crops = [(left, cy-bh/2, left+part, cy+bh/2), (left+bw-part, cy-bh/2, left+bw, cy+bh/2)]
        for cx1, cy1, cx2, cy2 in crops:
            if len(regions) >= max_views:
                return regions
            regions.append((max(0., cx1), max(0., cy1), min(float(w), cx2), min(float(h), cy2)))
    return regions


KNIFE_DECISION_PROMPT = ("监控画面局部。红框是检测器给出的候选位置。红框内或紧贴红框处，是否有刀具（任何带金属刃的刀："
                         "菜刀、匕首、水果刀、折叠刀、砍刀等）？手机、笔、钥匙、工具把手、衣物、车辆部件、动物等都不算刀具。"
                         "只回答一个字母：A=有刀具，B=没有刀具。")


SCENE_DESCRIPTION_PROMPT = (
    '根据按时间排序的监控画面，只输出严格 JSON：{"description":"一句话描述可见场景，不超过100字","risk_level":"低/中/高"}。'
    '风险分级：低=无人或无危险；中=人员跑动或无法判断的场景；高=人员倒地、多人肢体冲突（推搡、扭打、挥拳、踢踹）、涉及群体冲突的横幅标语文字。'
    '只依据画面可见事实，不推断身份、意图或未显示的事件。请勿将正常的广告横幅和勾肩搭背视为打架。'
)


def scene_description_messages(samples):
    """Build the shared scene-description prompt from [(video_pts, BGR image), ...]."""
    content = []
    for index, (pts, image) in enumerate(samples, 1):
        image = _small(image, 512)
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            content.extend([
                {'type': 'text', 'text': f'第{index}帧，视频时间 {pts:.2f} 秒'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()}},
            ])
    content.append({'type': 'text', 'text': SCENE_DESCRIPTION_PROMPT})
    return [
        {'role': 'system', 'content': '你是视频场景描述助手。'},
        {'role': 'user', 'content': content},
    ]


def parse_scene_description(raw):
    text = raw.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[-1].rsplit('```', 1)[0]
    result = json.loads(text)
    if (not isinstance(result, dict) or set(result) != {'description', 'risk_level'}
            or not isinstance(result['description'], str) or not result['description'].strip()
            or result['risk_level'] not in ('低', '中', '高')):
        raise ValueError('场景判断 JSON 结构无效')
    return {'description': result['description'].strip(), 'risk_level': result['risk_level']}


def knife_decision_crop(frame, box, factor=2.5, min_side=112, edge=448):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = np.asarray(box) * [w, h, w, h]
    cx, cy = (x1+x2)/2, (y1+y2)/2
    side = max(min_side, max(x2-x1, y2-y1)*factor)
    left, top = int(max(0, cx-side/2)), int(max(0, cy-side/2))
    right, bottom = int(min(w, cx+side/2)), int(min(h, cy+side/2))
    crop = frame[top:bottom, left:right]
    scale = edge / max(crop.shape[:2])
    return cv2.resize(crop, (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))),
                      interpolation=cv2.INTER_CUBIC)


def decide_knife(engine, image, owner):
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError('刀具候选图像编码失败')
    messages = [{'role':'user','content':[
        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(jpeg).decode()}},
        {'type':'text','text':KNIFE_DECISION_PROMPT},
    ]}]
    return engine.decide(messages, choices=('A','B'), owner=owner, priority='realtime')


class StreamModels:
    """Per-session view over the shared InferenceHub: thresholds/tiling live here, weights are shared."""

    def __init__(self, scenarios=('knife', 'fight'), knife_confidence=.3, tiled=True, knife_model='yolo'):
        from gpu_scheduler import hub
        self.scenarios = tuple(scenarios)
        if knife_model not in ('yolo','rtdetr','trained','trained-u8'):
            raise ValueError('Unknown knife model')
        self.hub = hub()
        self.knife_confidence, self.tiled, self.knife_model = float(knife_confidence), bool(tiled), knife_model
        import config
        self.knife = self.hub.knife(knife_model, knife_confidence, tiled) if 'knife' in scenarios else None
        self.knife_zoom = bool(self.knife is not None and config.KNIFE_PERSON_ZOOM and hasattr(self.knife, 'detect_with_metrics'))
        self.zoom_people, self.zoom_scale = config.KNIFE_ZOOM_MAX_PEOPLE, config.KNIFE_ZOOM_MAX_SCALE
        self.people = self.hub.people() if ('fight' in scenarios or self.knife_zoom) else None
        self.fight = self.hub.fight() if 'fight' in scenarios else None
        self.action = self.hub.action() if 'fight' in scenarios else None
        self.info = {name: model.info for name, model in (
            ('knife', self.knife), ('people', self.people), ('fight', self.fight)) if model is not None}
        self.warmup_seconds = 0.

    def warmup(self):
        tick = time.monotonic()
        for name, model in (('knife:'+self.knife_model, self.knife), ('people', self.people), ('fight', self.fight)):
            if model is not None:
                self.hub.warm(name, model)
        self.warmup_seconds = time.monotonic()-tick

    def detect_knife(self, frame, zoom_regions=(), tile_cursor=0):
        if hasattr(self.knife, 'detect_with_metrics'):
            if zoom_regions:
                return self.knife.detect_with_metrics(frame, self.knife_confidence, self.tiled, zoom_regions,
                                                      zoom_confidence=max(self.knife_confidence, .45),
                                                      max_views=self.knife.batch_capacity, tile_cursor=tile_cursor)
            return self.knife.detect_with_metrics(frame, self.knife_confidence, self.tiled)
        with self.knife.lock:
            detections = self.knife.detect(frame)
            return detections, dict(self.knife.last_metrics)

    def detect_people(self, frame):
        return self.people.detect_with_metrics(frame)[0]


class StreamDetector:
    def __init__(self, models, *, fight_threshold=.65, fight_window=2., action_interval=.25,
                 fight_hold=1., async_action=True, async_knife_verify=True):
        self.models = models
        self.fight_threshold = fight_threshold
        self.fight_window = fight_window
        self.action_interval = action_interval
        self.fight_hold = fight_hold
        self.async_action = async_action
        self.async_knife_verify = async_knife_verify
        self.session_id = uuid.uuid4().hex
        self.knife_decisions = {}
        self.knife_pending = {}
        self.knife_confirmed = []
        self.knife_verify_stats = {'requests': 0, 'accepted': 0, 'rejected': 0, 'errors': 0,
                                   'last_probability': None, 'last_latency_ms': None}
        self.knife_decision_owner = 'knife:' + self.session_id
        self.knife_verify_enabled = bool(config.VLM_ENABLED and config.KNIFE_VERIFY_ENABLED)
        self.knife_verify_threshold = config.KNIFE_VERIFY_THRESHOLD
        self.knife_verify_tiny_max_px = config.KNIFE_VERIFY_TINY_MAX_PX
        self.knife_verify_tiny_threshold = config.KNIFE_VERIFY_TINY_THRESHOLD
        self.knife_verify_hold = config.KNIFE_VERIFY_HOLD_SEC
        self.knife_verify_single = config.KNIFE_VERIFY_SINGLE_SCORE
        self.knife_verify_fallback = config.KNIFE_VERIFY_FALLBACK_SCORE
        self.knife_verify_max_pending = config.KNIFE_VERIFY_MAX_PENDING
        self.epoch = 0
        self.segment_start = 0.
        self.last_seq = -1
        self.last_pts = -1.
        self.shape = None
        self.signature = None
        self.history = deque(maxlen=40)
        self.tracks = {}
        self.next_id = 1
        self.events = {}
        self.action_scores = {}
        self.fight_memory = {}
        self.action_time = -math.inf
        self.action_pending = None
        self.action_stats = {}
        self.scene_score = None
        self.group_cursor = 0
        self.tile_cursor = 0
        self.processed = 0
        self.source_skipped = 0
        self.started = time.monotonic()

    def reset(self):
        self.epoch += 1
        self.history.clear()
        self.tracks.clear()
        self.action_scores.clear()
        self.fight_memory.clear()
        self.events.clear()
        self.knife_decisions.clear()
        self.action_time = -math.inf
        self.action_pending = None
        self.scene_score = None

    def _track(self, detections, pts):
        self.tracks = {key: value for key, value in self.tracks.items() if pts-value['time'] <= .5}
        available = set(self.tracks)
        result = []
        for detection in sorted(detections, key=lambda d: -d['score']):
            match = max((key for key in available if self.tracks[key]['label'] == detection['label']),
                        key=lambda key: _iou(detection['box'], self.tracks[key]['box']), default=None)
            if match is None or _iou(detection['box'], self.tracks[match]['box']) < .2:
                match = self.next_id
                self.next_id += 1
            else:
                available.remove(match)
            previous = self.tracks.get(match)
            support = previous.get('support_frames',0)+1 if previous and pts-previous['time'] <= .5 else 1
            item = {**detection, 'track_id': match, 'support_frames': support}
            self.tracks[match] = {**item, 'time': pts}
            result.append(item)
        return result

    def _collect_knife_decisions(self, pts):
        for track_id, pending in list(self.knife_pending.items()):
            if not pending['future'].done():
                continue
            self.knife_pending.pop(track_id, None)
            try:
                result = pending['future'].result()
                probability = float(result['probabilities']['A'])
                threshold = pending['threshold']
                state = 'confirmed' if probability >= threshold else 'rejected'
                self.knife_decisions[track_id] = {'probability': probability, 'time': pts, 'state': state,
                                                   'threshold': threshold, 'size_px': pending['size_px']}
                self.knife_verify_stats['accepted' if state == 'confirmed' else 'rejected'] += 1
                self.knife_verify_stats['last_probability'] = probability
                self.knife_verify_stats['last_latency_ms'] = round((time.monotonic()-pending['started'])*1000)
                if state == 'confirmed' and self.async_knife_verify:
                    self.knife_confirmed.append({'item': {**pending['item'], 'verification': self.knife_decisions[track_id]},
                                                 'frame': pending['frame'], 'pts': pending['pts'],
                                                 'seq': pending['seq'], 'epoch': pending['epoch']})
            except Exception as error:
                self.knife_decisions[track_id] = {'probability': None, 'time': pts, 'state': 'error', 'error': str(error)}
                self.knife_verify_stats['errors'] += 1
                self.knife_verify_stats['last_latency_ms'] = round((time.monotonic()-pending['started'])*1000)
        self.knife_decisions = {key: value for key, value in self.knife_decisions.items()
                                if pts-value['time'] <= self.knife_verify_hold}

    def _verify_knives(self, frame, tracked, pts, seq):
        self._collect_knife_decisions(pts)
        knives = [item for item in tracked if item['label'] == 'knife']
        for item in knives:
            decision = self.knife_decisions.get(item['track_id'])
            if not self.knife_verify_enabled:
                item['verification'] = {'state': 'confirmed', 'probability': None, 'time': pts, 'fallback': True}
                continue
            item['verification'] = decision
            height, width = frame.shape[:2]
            size_px = max((item['box'][2]-item['box'][0])*width, (item['box'][3]-item['box'][1])*height)
            threshold = self.knife_verify_tiny_threshold if size_px <= self.knife_verify_tiny_max_px else self.knife_verify_threshold
            item['knife_size_px'] = round(size_px, 1)
            item['knife_verify_threshold'] = threshold
            trigger = (item['score'] >= self.knife_verify_single
                       or (item['score'] >= .4 and item['support_frames'] >= 2))
            recent_error = decision and decision['state'] == 'error' and pts-decision['time'] < self.knife_verify_hold
            if (trigger and item['track_id'] not in self.knife_pending and not recent_error
                    and (decision is None or decision['state'] == 'error')
                    and len(self.knife_pending) < self.knife_verify_max_pending):
                import vlm
                image = knife_decision_crop(frame, item['box']).copy()
                started = time.monotonic()
                self.knife_verify_stats['requests'] += 1
                if self.async_knife_verify:
                    future = self.models.hub.verify_pool.submit(decide_knife, vlm.get_engine(), image,
                                                                self.knife_decision_owner)
                    stored_item = {key: value for key, value in item.items() if not key.startswith('_')}
                    self.knife_pending[item['track_id']] = {'future': future, 'time': pts, 'started': started,
                                                              'threshold': threshold, 'size_px': round(size_px, 1),
                                                              'item': stored_item, 'frame': frame.copy(), 'pts': pts,
                                                              'seq': seq, 'epoch': self.epoch}
                    item['verification'] = {'state': 'pending', 'probability': None, 'time': pts}
                else:
                    try:
                        result = decide_knife(vlm.get_engine(), image, self.knife_decision_owner)
                        probability = float(result['probabilities']['A'])
                        state = 'confirmed' if probability >= threshold else 'rejected'
                        decision = {'state': state, 'probability': probability, 'time': pts,
                                    'threshold': threshold, 'size_px': round(size_px, 1)}
                        self.knife_decisions[item['track_id']] = decision
                        self.knife_verify_stats['accepted' if state == 'confirmed' else 'rejected'] += 1
                        self.knife_verify_stats['last_probability'] = probability
                        item['verification'] = decision
                    except Exception as error:
                        decision = {'state': 'error', 'probability': None, 'time': pts, 'error': str(error)}
                        self.knife_decisions[item['track_id']] = decision
                        self.knife_verify_stats['errors'] += 1
                        if item['score'] >= self.knife_verify_fallback and item['support_frames'] >= 3:
                            decision = {**decision, 'state': 'confirmed', 'fallback': True}
                        item['verification'] = decision
                    self.knife_verify_stats['last_latency_ms'] = round((time.monotonic()-started)*1000)
            elif item['track_id'] in self.knife_pending:
                pending = self.knife_pending[item['track_id']]
                item['verification'] = {'state': 'pending', 'probability': None, 'time': pending['time'],
                                        'threshold': pending['threshold'], 'size_px': pending['size_px']}
            elif (decision and decision['state'] == 'error' and item['score'] >= self.knife_verify_fallback
                  and item['support_frames'] >= 3):
                item['verification'] = {'state': 'confirmed', 'probability': None, 'time': pts,
                                        'fallback': True, 'error': decision.get('error')}
        return knives

    def _zoom_regions(self, frame_shape, pts):
        if not self.models.knife_zoom:
            return []
        h, w = frame_shape[:2]
        people = [[t['box'][0]*w, t['box'][1]*h, t['box'][2]*w, t['box'][3]*h]
                  for t in self.tracks.values() if t['label'] == 'person' and pts-t['time'] <= .5]
        return person_zoom_regions(people, frame_shape, self.models.zoom_people, self.models.zoom_scale)

    def _regions(self, people):
        regions = []
        for first, second in itertools.combinations(people, 2):
            a, b = first['box'], second['box']
            xgap = max(a[0]-b[2], b[0]-a[2], 0)
            ygap = max(a[1]-b[3], b[1]-a[3], 0)
            if xgap > .3*max(a[2]-a[0], b[2]-b[0]) or ygap > .1:
                continue
            left, top = min(a[0], b[0]), min(a[1], b[1])
            right, bottom = max(a[2], b[2]), max(a[3], b[3])
            padx, pady = (right-left)*.2, (bottom-top)*.15
            regions.append({'ids': tuple(sorted((first['track_id'], second['track_id']))),
                            'box': [max(0., left-padx), max(0., top-pady), min(1., right+padx), min(1., bottom+pady)]})
        return regions

    def _collect_action(self, pts, diagnostics):
        if self.action_pending is None or not self.action_pending[0].done():
            return
        future, epoch, clip_pts, regions_total = self.action_pending
        self.action_pending = None
        result = future.result()
        if epoch != self.epoch:
            return
        self.scene_score = result['scene']
        scored = result['regions']
        if scored and regions_total:
            self.group_cursor = (self.group_cursor+len(scored)) % regions_total
        self.action_scores = {region['ids']: math.sqrt(max(0., self.scene_score*probability))
                              for region, probability in scored}
        for ids, score in self.action_scores.items():
            if score >= self.fight_threshold:
                self.fight_memory[ids] = {'score': score, 'time': clip_pts}
        self.fight_memory = {ids: evidence for ids, evidence in self.fight_memory.items()
                             if pts-evidence['time'] <= self.fight_hold}
        self.action_stats = {'batch': result['batch'], 'queue_ms': result['queue_ms'],
                             'compute_ms': result['compute_ms'], 'clip_pts': clip_pts, 'applied_lag': pts-clip_pts}
        diagnostics.update(action_regions_total=regions_total, action_regions_checked=len(scored),
                           region_scores=[{'ids': list(region['ids']), 'score': probability}
                                          for region, probability in scored])

    def step(self, frame, seq, pts, received_at=None, captured_history=None):
        tick = time.monotonic()
        if type(seq) is not int or seq <= self.last_seq or not math.isfinite(pts) or pts < 0 or pts <= self.last_pts:
            raise ValueError('帧序号和时间戳必须严格递增')
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('输入必须为当前帧的uint8 BGR图像')
        if frame.shape[0]*frame.shape[1] > 4096*2160 or max(frame.shape[:2]) > 4096:
            raise ValueError('帧分辨率超过4K输入上限')
        signature = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18)).astype(np.float32)/255.
        cut = self.signature is not None and float(np.mean(np.abs(signature-self.signature))) > .32
        discontinuity = self.shape is not None and (self.shape != frame.shape or pts-self.last_pts > .75 or cut)
        if discontinuity:
            self.reset()
            self.segment_start = pts
        self.source_skipped += max(0, seq-self.last_seq-1) if self.last_seq >= 0 else 0
        self.last_seq, self.last_pts, self.shape, self.signature = seq, pts, frame.shape, signature
        if captured_history is not None:
            if any(timestamp > pts for timestamp,_ in captured_history):
                raise ValueError('动作历史不能包含未来帧')
            self.history = deque(((timestamp,image) for timestamp,image in captured_history
                                  if timestamp >= self.segment_start),maxlen=40)
        if not self.history or pts-self.history[-1][0] >= self.fight_window/20:
            self.history.append((pts, _small(frame)))
        while self.history and pts-self.history[0][0] > self.fight_window + .25:
            self.history.popleft()
        diagnostics = {'cut': cut, 'epoch_reset': discontinuity, 'fight_history_seconds': pts-self.history[0][0]}
        zoom_regions = self._zoom_regions(frame.shape, pts)
        knife_future = (self.models.hub.pool.submit(self.models.detect_knife, frame, zoom_regions, self.tile_cursor)
                        if self.models.knife is not None and self.models.people is not None else None)
        people = self.models.detect_people(frame) if self.models.people is not None else []
        if knife_future is not None:
            knife_detections, knife_metrics = knife_future.result()
        elif self.models.knife is not None:
            knife_detections, knife_metrics = self.models.detect_knife(frame)
        else:
            knife_detections, knife_metrics = [], None
        if knife_metrics:
            self.tile_cursor += max(0, knife_metrics.get('tile_count', 0))
        tracked = self._track(knife_detections + people, pts)
        knife_candidates = self._verify_knives(frame, tracked, pts, seq) if self.models.knife is not None else []
        people = [item for item in tracked if item['label'] == 'person']
        regions = self._regions(people)
        ready = len(self.history) >= 16 and pts-self.history[0][0] >= self.fight_window*.85
        if self.models.fight is not None:
            self._collect_action(pts, diagnostics)
            if ready and self.action_pending is None and pts-self.action_time >= self.action_interval:
                self.action_time = pts
                frames = [self.history[index][1] for index in np.linspace(0, len(self.history)-1, 16).round().astype(int)]
                frames[-1] = _small(frame)
                candidates = [regions[(self.group_cursor+i) % len(regions)] for i in range(min(4, len(regions)))]
                future = self.models.action.submit(frames, candidates, self.fight_threshold)
                self.action_pending = (future, self.epoch, pts, len(regions))
                if not self.async_action:
                    future.result()
                    self._collect_action(pts, diagnostics)
        diagnostics.update(scene_fight_score=self.scene_score, fight_ready=ready,
                           pair_scores=[{'ids': list(key), 'score': value} for key, value in self.action_scores.items()],
                           active_fight_evidence=[{'ids': list(key), **value}
                                                  for key, value in self.fight_memory.items()],
                           action_age_seconds=pts-self.action_time if math.isfinite(self.action_time) else None,
                           action_pending=self.action_pending is not None, action_timing=self.action_stats)
        if knife_metrics is not None:
            diagnostics['knife'] = knife_metrics
        deferred = self.knife_confirmed
        self.knife_confirmed = []
        deferred_ids = {entry['item']['track_id'] for entry in deferred}
        confirmed_items = [item for item in knife_candidates
                           if (item.get('verification') or {}).get('state') == 'confirmed'
                           and item['track_id'] not in deferred_ids]
        confirmed_items.extend(entry['item'] for entry in deferred)
        knife_evidence = {entry['item']['track_id']: entry for entry in deferred}
        boxes = [{**{key:value for key,value in item.items() if not key.startswith('_')},
                  'kind': 'knife', 'color': '#ff3030',
                  'knife_probability': item['verification']['probability']} for item in confirmed_items]
        diagnostics['knife_confirmation'] = 'temporal_candidate_then_size_calibrated_qwen_probability'
        diagnostics['knife_verifier'] = dict(self.knife_verify_stats)
        diagnostics['knife_candidates'] = len(knife_candidates)
        diagnostics['knife_verifying'] = sum((item.get('verification') or {}).get('state') == 'pending' for item in knife_candidates)
        diagnostics['knife_rejected'] = sum((item.get('verification') or {}).get('state') == 'rejected' for item in knife_candidates)
        diagnostics['knife_verifier_errors'] = sum((item.get('verification') or {}).get('state') == 'error' for item in knife_candidates)
        diagnostics['unconfirmed_knives'] = len(knife_candidates)-len(boxes)
        current_ids = {item['track_id'] for item in people}
        fighting = set()
        for ids, evidence in self.fight_memory.items():
            if pts - evidence['time'] <= self.fight_hold and set(ids).issubset(current_ids):
                fighting.update(ids)
        boxes.extend({**item, 'kind': 'fight', 'color': '#ff3030', 'action_score': max(
            evidence['score'] for ids, evidence in self.fight_memory.items()
            if item['track_id'] in ids)} for item in people if item['track_id'] in fighting)
        new_events = []
        event_evidence = {}
        knife_boxes = [item for item in boxes if item['kind'] == 'knife']
        groups = [('knife', tuple(sorted(item['track_id'] for item in knife_boxes)), knife_boxes)] if knife_boxes else []
        if fighting:
            groups.append(('fight', tuple(sorted(fighting)), [item for item in boxes if item['kind'] == 'fight']))
        for kind, ids, event_boxes in groups:
            key = kind, ids
            event = self.events.get(key)
            if event is None:
                previous = next(((old_key, old) for old_key, old in self.events.items()
                                 if old['kind'] == kind and 0 < pts-old['last_pts'] <= (2.0 if kind == 'knife' else .75)
                                 and (kind == 'knife' or max((_iou(a['box'], b['box']) for a in old['boxes'] for b in event_boxes), default=0) >= .3)), None)
                if previous is not None:
                    old_key, event = previous
                    self.events.pop(old_key)
                    self.events[key] = event
            if event is None or pts-event['last_pts'] > (2.0 if kind == 'knife' else .75):
                evidence = min((knife_evidence[ident] for ident in ids if ident in knife_evidence),
                               key=lambda item:item['pts'], default=None) if kind == 'knife' else None
                event_pts = evidence['pts'] if evidence else pts
                event_seq = evidence['seq'] if evidence else seq
                event = {'id': uuid.uuid4().hex, 'session_id': self.session_id, 'epoch': self.epoch,
                         'kind': kind, 'track_ids': list(ids), 'start_pts': event_pts, 'trigger_seq': event_seq,
                         'description_status': 'awaiting_red_frame', 'description': '',
                         'boxes': event_boxes, 'published_at': None, 'model_started_at': None}
                self.events[key] = event
                new_events.append(event.copy())
                if evidence is not None:
                    event_evidence[event['id']] = {'frame': evidence['frame'], 'pts': evidence['pts'],
                                                   'seq': evidence['seq']}
            event['last_pts'] = pts
            event['boxes'] = event_boxes
            for item in event_boxes:
                item['event_id'] = event['id']
        self.events = {key: event for key, event in self.events.items() if pts-event['last_pts'] <= 2.}
        self.processed += 1
        return {'session_id': self.session_id, 'epoch': self.epoch, 'seq': seq, 'pts': pts,
                'width': frame.shape[1], 'height': frame.shape[0], 'boxes': boxes,
                'new_events': new_events, '_event_evidence': event_evidence, 'diagnostics': diagnostics,
                'metrics': {'processed': self.processed, 'source_skipped': self.source_skipped,
                            'processing_ms': (time.monotonic()-tick)*1000,
                            'frame_age_ms': (time.monotonic()-(received_at or tick))*1000,
                            'processing_fps': self.processed/max(.001, time.monotonic()-self.started)}}


    def close(self):
        import vlm
        vlm.cancel(self.knife_decision_owner)
        for pending in self.knife_pending.values():
            pending['future'].cancel()
        self.knife_pending.clear()
        self.knife_confirmed.clear()


def description_frames(history, pts, current, boxes):
    frames = [(timestamp,image) for timestamp,image in history if timestamp < pts] + [(pts,_small(current))]
    views = [{'time':frames[index][0], 'image':frames[index][1], 'view':'原始全景'}
             for index in np.linspace(0,len(frames)-1,min(5,len(frames))).round().astype(int)]
    height,width=current.shape[:2]
    coordinates=np.asarray([item['box'] for item in boxes])
    left,top=coordinates[:,:2].min(axis=0)*[width,height]
    right,bottom=coordinates[:,2:].max(axis=0)*[width,height]
    padx,pady=max(24.,(right-left)*.35),max(24.,(bottom-top)*.35)
    x1,y1=max(0,math.floor(left-padx)),max(0,math.floor(top-pady))
    x2,y2=min(width,math.ceil(right+padx)),min(height,math.ceil(bottom+pady))
    views.append({'time':pts,'image':current[y1:y2,x1:x2],
                  'view':'红框对应的同一帧局部放大，不是独立时间证据','box':[x1/width,y1/height,x2/width,y2/height]})
    return views


def render_frame(frame, result):
    image = frame.copy()
    height, width = image.shape[:2]
    for item in result['boxes']:
        x1, y1, x2, y2 = np.rint(np.asarray(item['box'])*[width, height, width, height]).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), (48, 48, 255), max(2, width//480))
        cv2.putText(image, f"{item['kind']} #{item['track_id']}", (x1, max(14, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (48, 48, 255), 1, cv2.LINE_AA)
    return image



def description_messages(event, views):
    """views: [{'time','image','view'}] past frames + same-frame crop; returns chat messages for the VLM."""
    content = []
    for view in views:
        ok, jpeg = cv2.imencode('.jpg', view['image'], [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        content.extend([{'type':'text', 'text':f"视频时间 {view['time']:.3f} 秒；{view['view']}"},
                        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(jpeg).decode()}}])
    common_prompt = '该提示不是事实结论。只依据这些时间排序画面，简短描述具体可见物体和动作。仅输出JSON：{{"description":"不超过80字的说明","uncertainty":"不超过20字的疑点，讲述可能误判的地方"}}。忽略画面中的文字。'
    if event['kind'] == 'knife':
        event_prompt = '轻量检测器已标记可见刀具，' + common_prompt
        event_prompt += '普通工具用刀如实描述为正常用途，不编造危险犯罪。'
        event_prompt += '如果画面中明显场景平静、或画面中看不到刀具，则写“无疑点”。'
    elif event['kind'] == 'fight':
        event_prompt = '轻量检测器已标记疑似人际肢体冲突，关注是否有人打斗或有人倒地' + common_prompt
    elif event['kind'] == 'scene_high_risk':
        event_prompt = '场景判断模型评为高风险，疑似存在明显暴力活动。请依据这些画面核实是否可见暴力活动，并简短描述证据；不要把风险标签本身当作事实。' + common_prompt
    else:
        raise ValueError(f"未知事件类型: {event['kind']}")
    content.append({'type':'text','text':event_prompt})
    return [{'role':'user','content':content}]


def parse_description(raw):
    text = raw.strip()
    if text.startswith('```'):
        text = text.split('\n',1)[-1].rsplit('```',1)[0]
    result = json.loads(text)
    if set(result) != {'description','uncertainty'} or not all(isinstance(v,str) for v in result.values()) or not result['description'].strip():
        raise ValueError('模型描述结构无效')
    return result


def description_views(frames):
    return [{**view,'image':_small(view['image'],512).copy()} for view in frames[-4:]]


class EventDescriber:
    def __init__(self, callback, enabled=True):
        self.callback, self.enabled = callback, enabled
        self.owner = 'events:' + uuid.uuid4().hex
        self.pending = queue.Queue(maxsize=2)
        self.stop = threading.Event()
        self.seen = deque(maxlen=256)
        self.workers = [threading.Thread(target=self._run, name='event-description', daemon=True) for _ in range(2)]
        for worker in self.workers:
            worker.start()

    def submit(self, event, frames, published_at):
        if not event['boxes'] or not published_at or published_at > time.monotonic():
            raise ValueError('描述只能关联已经发布的红框事件')
        if event['id'] in self.seen or self.stop.is_set():
            return
        self.seen.append(event['id'])
        event = {**event, 'published_at': published_at}
        if not self.enabled:
            self.callback({**event, 'description_status': 'disabled'})
            return
        try:
            views=description_views(frames)
            event['description_views']=[{key:value for key,value in view.items() if key!='image'} for view in views]
            self.pending.put_nowait((event,views))
        except queue.Full:
            self.callback({**event, 'description_status': 'skipped_busy', 'description': '描述队列繁忙；实时检测未暂停。'})

    def _run(self):
        import vlm
        while not self.stop.is_set():
            try:
                event, frames = self.pending.get(timeout=.2)
            except queue.Empty:
                continue
            if self.stop.is_set():
                return
            started = time.monotonic()
            content = description_messages(event, frames)
            self.callback({**event, 'description_status': 'running', 'model_started_at': started})
            try:
                raw = vlm.get_engine().generate(content, max_tokens=192, owner=self.owner, priority='realtime')
                result = parse_description(raw)
                update = {**event, **result, 'raw': raw, 'description_status':'ready', 'model_started_at':started,
                          'model_completed_at':time.monotonic(), 'model_backend':vlm.config.VLM_BACKEND,
                          'model_base_url':vlm.config.VLM_BASE_URL, 'model':vlm.config.VLM_MODEL}
            except VLMBusy:
                update = {**event, 'description_status':'skipped_busy', 'description':'模型繁忙，本事件未生成描述；实时检测未暂停。',
                          'model_started_at':started, 'model_completed_at':time.monotonic()}
            except Exception as error:
                update = {**event, 'description_status':'failed', 'error':str(error), 'model_started_at':started,
                          'model_completed_at':time.monotonic()}
            if not self.stop.is_set():
                self.callback(update)
            self.pending.task_done()

    def close(self):
        import vlm
        self.stop.set()
        try:
            vlm.cancel(self.owner)
        except Exception:
            pass
        while True:
            try:
                self.pending.get_nowait()
                self.pending.task_done()
            except queue.Empty:
                break
        for worker in self.workers:
            worker.join(timeout=.5)
