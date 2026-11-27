"""Persistent offline identity jobs, independent of live detection and its DB."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import threading
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config

router = APIRouter(prefix='/api/identity', tags=['identity'])
TERMINAL = {'completed', 'cancelled', 'failed', 'interrupted'}
_manager = None
_manager_lock = threading.Lock()


def root_dir():
    return config.DATA_DIR / 'identity'


def checked_job(job_id):
    if not re.fullmatch(r'[0-9a-f]{12}', job_id):
        raise HTTPException(404, '人物分析任务不存在')
    path = root_dir() / job_id
    if not (path / 'job.json').is_file():
        raise HTTPException(404, '人物分析任务不存在')
    return path


def read_job(path):
    return json.loads((path / 'job.json').read_text(encoding='utf-8'))


class Jobs:
    def __init__(self):
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='identity-offline')
        self.capacity = threading.BoundedSemaphore(4)
        self.stops = {}
        self.futures = {}
        self.closed = False
        root_dir().mkdir(parents=True, exist_ok=True)
        for file in root_dir().glob('*/job.json'):
            try:
                job = read_job(file.parent)
                if job['status'] not in TERMINAL:
                    self.update(file.parent, status='interrupted', error='服务曾停止，任务未完成；请重新提交录像')
            except (ValueError, OSError, KeyError):
                pass

    def update(self, directory, **values):
        from identity_pipeline import write_json
        with self.lock:
            job = read_job(directory) if (directory / 'job.json').exists() else {}
            job.update(values)
            job['updated_at'] = datetime.now().isoformat(timespec='seconds')
            write_json(directory / 'job.json', job)

    def reserve(self):
        with self.lock:
            if self.closed or not self.capacity.acquire(blocking=False):
                raise HTTPException(429, '人物分析队列已满，请等待当前任务完成')

    def submit(self, directory):
        stop = threading.Event()
        with self.lock:
            self.stops[directory.name] = stop
            try:
                future = self.pool.submit(self.run, directory, stop)
                self.futures[directory.name] = future
            except Exception:
                self.stops.pop(directory.name, None)
                raise
        future.add_done_callback(lambda _: self.capacity.release())

    def run(self, directory, stop):
        from identity_pipeline import Cancelled, analyze
        try:
            with self.lock:
                if stop.is_set():
                    self.update(directory, status='cancelled', stage='cancelled')
                    return
                job = read_job(directory)
                self.update(directory, status='processing', stage='cleaning' if job.get('cleanup') else 'loading', progress=0)
            update = lambda **values: self.update(directory, **values)
            if job.get('cleanup'):
                from identity_cleanup import clean
                result = clean(directory / job['input'], directory, job['options'], update, stop.is_set,
                               checked_job(job['cleanup']['source_job_id']), job['cleanup'])
            else:
                result = analyze(directory / job['input'], directory, job['options'], update, stop.is_set)
            with self.lock:
                if stop.is_set():
                    raise Cancelled()
                self.update(directory, status='completed', stage='completed', progress=100,
                            person_count=len(result['persons']), wall_seconds=result['wall_seconds'], warnings=result['warnings'])
        except Cancelled:
            self.update(directory, status='cancelled', stage='cancelled')
        except Exception as exc:
            import logging
            logging.getLogger('traffic.identity').exception('Identity analysis failed: %s', directory.name)
            self.update(directory, status='cancelled' if stop.is_set() else 'failed', error=str(exc), stage='stopped')
        finally:
            with self.lock:
                self.stops.pop(directory.name, None)
                self.futures.pop(directory.name, None)
            # Large incomplete output is not useful after cancellation/failure.
            for name in ('preview.avi',):
                (directory / name).unlink(missing_ok=True)

    def cancel(self, directory):
        with self.lock:
            job = read_job(directory)
            if job['status'] in TERMINAL:
                raise HTTPException(409, '任务已经结束')
            stop = self.stops.get(directory.name)
            if stop is None:
                raise HTTPException(409, '任务尚在上传，请取消上传或稍后重试')
            stop.set()
            future = self.futures.get(directory.name)
            queued_cancelled = future is not None and future.cancel()
            self.update(directory, status='cancelled' if queued_cancelled else 'cancelling',
                        stage='cancelled' if queued_cancelled else 'cancelling')
            if queued_cancelled:
                self.stops.pop(directory.name, None)
                self.futures.pop(directory.name, None)
        import vlm
        vlm.cancel('identity:' + directory.name)

    def delete(self, directory):
        with self.lock:
            if not (directory / 'job.json').is_file():
                raise HTTPException(404, '人物分析任务不存在')
            job = read_job(directory)
            if job.get('status') not in TERMINAL:
                raise HTTPException(409, '分析任务运行中，结束后才能删除')
            shutil.rmtree(directory)

    def shutdown(self):
        with self.lock:
            self.closed = True
            for key, stop in self.stops.items():
                stop.set()
                import vlm
                vlm.cancel('identity:' + key)
        self.pool.shutdown(wait=True)


def manager():
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = Jobs()
        return _manager


def shutdown():
    if _manager is not None:
        _manager.shutdown()


@router.get('/status')
def status():
    from identity_models import activate_dependencies
    activate_dependencies()
    import importlib.util
    model_root = Path(os.environ.get('IDENTITY_MODEL_DIR', str(Path(__file__).parent / 'models/identity')))
    models = {size: len(list(model_root.glob(f'osnet_{size}_msmt17_*.pth'))) == 1 for size in ('x0_5', 'x1_0')}
    scipy_ready = importlib.util.find_spec('scipy') is not None
    ffmpeg_ready = shutil.which('ffmpeg') is not None
    from identity_backends import MODEL_NAMES, native_available
    available = {'legacy': scipy_ready and ffmpeg_ready and any(models.values()),
                 **{key: ffmpeg_ready and scipy_ready and native_available(key) for key in ('fdta', 'camel')}}
    tracking_models = {key: {'name': name, 'available': available[key], 'full_fps': True}
                       for key, name in MODEL_NAMES.items()}
    default_model = next((key for key in ('legacy', 'fdta', 'camel') if available[key]), 'legacy')
    return {'reid_available': models, 'ready': any(available.values()),
            'tracking_models': tracking_models, 'default_tracking_model': default_model,
            'max_upload_mb': config.MAX_UPLOAD_SIZE // (1024 * 1024), 'queue_capacity': 4,
            'refinement_available': ffmpeg_ready and native_available('camel'),
            'sample_fps_options': [8, 15, 30, 0],
            'requirements': {'association': scipy_ready, 'video_encoder': ffmpeg_ready}}


@router.get('/jobs')
def jobs():
    manager()
    rows = []
    for file in root_dir().glob('*/job.json'):
        try:
            row = read_job(file.parent)
            row.pop('input', None)
            rows.append(row)
        except (ValueError, OSError):
            continue
    return {'items': sorted(rows, key=lambda r: r.get('created_at', ''), reverse=True)}


@router.post('/jobs')
async def create(request: Request, file: UploadFile | None = File(None), source_task_id: str | None = Form(None),
                 sample_fps: int = Form(8), reid_model: str = Form('x1_0'),
                 describe: bool = Form(False), tracking_model: str = Form('legacy'),
                 refine_identity: bool = Form(False)):
    from identity_backends import MODEL_NAMES
    if not 0 <= sample_fps <= 240:
        raise HTTPException(422, '检测帧率须为 0–240；0 表示原视频帧率')
    if refine_identity and tracking_model == 'legacy':
        raise HTTPException(422, '离线身份复核适用于 FDTA 或 CAMELTrack')
    if tracking_model not in MODEL_NAMES:
        raise HTTPException(422, '请选择支持的跟踪模型')
    if tracking_model == 'legacy' and reid_model not in ('x0_5', 'x1_0'):
        raise HTTPException(422, '请选择支持的外观模型和检测采样设置')
    source_task_id = (source_task_id or '').strip() or None
    if (file is None) == (source_task_id is None):
        raise HTTPException(422, '请选择录像或传入运行记录任务')
    source_path = None
    source_task = None
    if source_task_id:
        import db
        source_task = db.get_task(source_task_id)
        if not source_task:
            raise HTTPException(404, '运行记录不存在')
        if source_task.get('status') in {'pending', 'processing'}:
            raise HTTPException(409, '运行记录仍在处理中，请完成后再进行人物分析')
        raw_path = source_task.get('file_path') or ''
        if re.match(r'^(https?|rtsp|rtmp|tcp|udp)://', raw_path, re.IGNORECASE):
            raise HTTPException(422, '该运行记录没有本地录像文件')
        source_path = Path(raw_path).resolve()
        upload_root = config.UPLOAD_DIR.resolve()
        if not source_path.is_relative_to(upload_root) or not source_path.is_file():
            raise HTTPException(409, '原始录像已不存在或不属于上传录像目录')
        filename = Path(source_task.get('filename') or source_path.name).name
        extension = source_path.suffix.lower()
        size = source_path.stat().st_size
        if size <= 0:
            raise HTTPException(422, '原始录像文件为空')
        if size > config.MAX_UPLOAD_SIZE:
            raise HTTPException(413, '录像超过上传大小限制')
    else:
        filename = Path(file.filename or '').name
        extension = Path(filename).suffix.lower()
    if extension not in config.ALLOWED_VIDEO_EXTS:
        raise HTTPException(422, '请选择支持的视频文件')
    availability = status()
    supported = availability.get('tracking_models', {}).get(tracking_model, {}).get('available',
                     tracking_model == 'legacy' and availability['ready'])
    if refine_identity and not availability.get('refinement_available', False):
        raise HTTPException(503, 'KPR 复核模型或依赖尚未准备完成')
    if not supported or (tracking_model == 'legacy' and not availability['reid_available'][reid_model]):
        raise HTTPException(503, '人物分析模型或依赖尚未准备完成')
    jobs_manager = manager()
    jobs_manager.reserve()
    submitted = False
    created = False
    directory = root_dir() / uuid.uuid4().hex[:12]
    try:
        directory.mkdir()
        created = True
        if shutil.disk_usage(root_dir()).free < 2 * config.MAX_UPLOAD_SIZE + 1024**3:
            raise HTTPException(507, '磁盘空间不足，请先清理历史录像')
        options = {'tracking_model': tracking_model, 'describe': describe, 'sample_fps': sample_fps,
                   'refine_identity': refine_identity}
        if tracking_model == 'legacy':
            options.update(reid_model=reid_model)
        jobs_manager.update(directory, id=directory.name, filename=filename,
                            input='input' + extension, status='uploading', stage='uploading', progress=0,
                            created_at=datetime.now().isoformat(timespec='seconds'), options=options,
                            actor=request.state.actor, source_task_id=source_task_id)
        if source_path:
            await asyncio.to_thread(shutil.copyfile, source_path, directory / ('input' + extension))
        else:
            size = 0
            with (directory / ('input' + extension)).open('wb') as output:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > config.MAX_UPLOAD_SIZE:
                        raise HTTPException(413, '视频超过上传大小限制')
                    output.write(chunk)
        if not size:
            raise HTTPException(422, '视频文件为空')
        jobs_manager.update(directory, bytes=size, status='pending', stage='queued')
        jobs_manager.submit(directory)
        submitted = True
        import audit
        audit.log_action(request.state.actor, 'identity.create', 'identity', directory.name,
                         {'filename': filename, 'tracking_model': tracking_model,
                          'source_task_id': source_task_id})
        return {'id': directory.name}
    finally:
        if file is not None:
            await file.close()
        if not submitted:
            jobs_manager.capacity.release()
            # Only this request's newly-created job directory can be removed.
            if created and directory.exists():
                shutil.rmtree(directory)


@router.get('/jobs/{job_id}')
def job(job_id: str):
    manager()
    directory = checked_job(job_id)
    row = read_job(directory)
    row.pop('input', None)
    if row['status'] == 'completed':
        row['result'] = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    return row


class CleanupRequest(BaseModel):
    min_observations: int = Field(1, ge=1, le=10000, strict=True)
    excluded_ids: list[str] = Field(default_factory=list, max_length=2000)


@router.post('/jobs/{job_id}/clean')
def clean_job(job_id: str, request: Request, body: CleanupRequest):
    from identity_cleanup import plan_cleanup
    parent = checked_job(job_id)
    original = read_job(parent)
    if original['status'] != 'completed':
        raise HTTPException(409, '任务完成后才能清理结果')
    report = json.loads((parent/'result.json').read_text(encoding='utf-8'))
    try:
        plan = plan_cleanup(report, body.min_observations, body.excluded_ids)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not plan['removed_ids']:
        raise HTTPException(422, '没有符合条件的编号，请调整筛选条件或手动勾选')
    if not (parent/original['input']).is_file():
        raise HTTPException(409, '原始录像已不在，无法重新生成视频')
    jobs_manager = manager()
    jobs_manager.reserve()
    directory = root_dir()/uuid.uuid4().hex[:12]
    created = submitted = False
    try:
        directory.mkdir(); created = True
        if shutil.disk_usage(root_dir()).free < 2 * config.MAX_UPLOAD_SIZE + 1024**3:
            raise HTTPException(507, '磁盘空间不足，请先清理历史录像')
        # Both paths are within this job store; the source video is read-only.
        os.link(parent/original['input'], directory/original['input'])
        cleanup = {**plan, 'source_job_id': job_id}
        options = {**original['options'], 'describe': False}
        jobs_manager.update(directory, id=directory.name, filename=original['filename'],
                            input=original['input'], status='pending', stage='queued', progress=0,
                            created_at=datetime.now().isoformat(timespec='seconds'), options=options,
                            actor=request.state.actor, cleanup=cleanup, bytes=original.get('bytes', 0))
        jobs_manager.submit(directory); submitted = True
        import audit
        audit.log_action(request.state.actor, 'identity.clean', 'identity', directory.name, cleanup)
        return {'id': directory.name, 'removed_ids': plan['removed_ids']}
    finally:
        if not submitted:
            jobs_manager.capacity.release()
            if created:
                shutil.rmtree(directory)


@router.post('/jobs/{job_id}/cancel')
def cancel(job_id: str):
    manager().cancel(checked_job(job_id))
    return {'ok': True}


@router.delete('/jobs/{job_id}')
def delete_job(job_id: str, request: Request):
    directory = checked_job(job_id)
    manager().delete(directory)
    import audit
    audit.log_action(request.state.actor, 'identity.delete', 'identity', job_id, {})
    return {'ok': True}


@router.get('/jobs/{job_id}/files/{name}')
def artifact(job_id: str, name: str):
    directory = checked_job(job_id)
    if read_job(directory)['status'] != 'completed':
        raise HTTPException(409, '任务尚未完成')
    if not (name in {'annotated.mp4', 'result.json', 'tracks.jsonl', 'timeline.csv', 'features.npz', 'raw-tracks.jsonl', 'refinement.json', 'lifecycle.json', 'recovery.json'}
            or re.fullmatch(r'(?:evidence|crop)-P\d{3,}-[0-2]\.jpg', name)):
        raise HTTPException(404, '结果文件不存在')
    path = directory / name
    if not path.is_file():
        raise HTTPException(404, '结果文件不存在')
    return FileResponse(path, media_type='video/mp4' if name.endswith('.mp4') else None)
