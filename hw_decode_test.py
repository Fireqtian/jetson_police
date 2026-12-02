"""Direct-camera RTSP preview sessions decoded with Jetson GStreamer."""
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

import cv2

import config
from video import GStreamerCapture

log = logging.getLogger("traffic.hw_decode_test")
_DB_PATH = Path(os.getenv(
    "VST_CAMERA_DB_PATH",
    str(config.DATA_DIR.parent / "vst-deploy/data/vst-volume/data/nvvst.db"),
)).expanduser()
_ORDER = {"摄像机1-主码流": 0, "摄像机1-子码流": 1, "摄像机2-主码流": 2, "摄像机2-子码流": 3}
_sessions = {}
_sessions_lock = threading.Lock()
_MAX_SESSIONS = 4


def _redact_error(value: str, direct_uri: str) -> str:
    """Strip RTSP user info even when GStreamer reformats an error URI."""
    value = str(value or "")
    if direct_uri:
        value = value.replace(direct_uri, "<direct-rtsp>")
    return re.sub(r"(?i)(rtsp://)[^/@\s\"'<>]+@([^/\s\"'<>]+)", r"\1<credentials>@\2", value)


def list_streams() -> list:
    """Read VST's configured camera input URLs locally; never return credentials."""
    if not _DB_PATH.is_file():
        raise RuntimeError("未找到摄像机 RTSP 配置数据库")
    uri = f"file:{_DB_PATH}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=2) as conn:
            rows = conn.execute(
                "SELECT d.NAME, s.STREAM_ID, s.STREAM_LIVE_URL, "
                "s.STREAM_RESOLUTION, s.STREAM_FRAMERATE, s.STREAM_ENCODING "
                "FROM SENSOR_DETAILS d JOIN SENSOR_STREAMS s ON s.SENSOR_ID=d.SENSOR_ID"
            ).fetchall()
    except sqlite3.Error as exc:
        raise RuntimeError("读取摄像机 RTSP 配置失败") from exc

    items = []
    for name, stream_id, direct_uri, resolution, fps, codec in rows:
        name, stream_id, direct_uri = str(name or ""), str(stream_id or ""), str(direct_uri or "")
        if name not in _ORDER or not stream_id or urlsplit(direct_uri).scheme.lower() != "rtsp":
            continue
        # The diagnostic page must connect to the camera input, not the VST proxy path.
        if urlsplit(direct_uri).path.startswith("/live/"):
            continue
        items.append({
            "id": stream_id,
            "name": name,
            "resolution": str(resolution or ""),
            "source_fps": str(fps or ""),
            "codec": str(codec or ""),
        })
    items.sort(key=lambda item: _ORDER.get(item["name"], 99))
    return items


def _direct_uri(stream_id: str) -> str:
    if not stream_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-" for char in stream_id):
        raise KeyError("无效的视频流 ID")
    uri = f"file:{_DB_PATH}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=2) as conn:
            row = conn.execute(
                "SELECT s.STREAM_LIVE_URL FROM SENSOR_STREAMS s "
                "JOIN SENSOR_DETAILS d ON d.SENSOR_ID=s.SENSOR_ID "
                "WHERE s.STREAM_ID=? AND d.NAME IN (?,?,?,?)",
                (stream_id, *tuple(_ORDER)),
            ).fetchone()
    except sqlite3.Error as exc:
        raise RuntimeError("读取摄像机 RTSP 地址失败") from exc
    direct_uri = str(row[0] or "") if row else ""
    parsed = urlsplit(direct_uri)
    if parsed.scheme.lower() != "rtsp" or not parsed.path or parsed.path.startswith("/live/"):
        raise KeyError("没有找到摄像机直连 RTSP 地址")
    return direct_uri


class DecodeTestSession:
    def __init__(self, stream: dict, direct_uri: str):
        self.id = uuid.uuid4().hex
        self.stream = stream
        self._direct_uri = direct_uri
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._thread = threading.Thread(target=self._run, name=f"hw-decode-{self.id[:8]}", daemon=True)
        self._capture = None
        self._jpeg = None
        self._sequence = 0
        self._frame_times = deque(maxlen=40)
        self._started_at = time.time()
        self._fps = 0.0
        self._width = self._height = 0
        self._decoder = "pending"
        self._status = "connecting"
        self._error = ""
        self._ended_at = 0.0

    def start(self):
        self._thread.start()

    def _run(self):
        capture = None
        try:
            capture = GStreamerCapture(self._direct_uri)
            self._capture = capture
            if not capture.isOpened():
                raise RuntimeError("GStreamer 无法打开摄像机流")
            with self._condition:
                self._status = "running"
                self._condition.notify_all()

            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    detail = _redact_error(getattr(capture, "last_error", ""), self._direct_uri)
                    raise RuntimeError(detail or "读取超时或没有解码帧")

                height, width = frame.shape[:2]
                display = frame
                max_edge = 1440
                if max(width, height) > max_edge:
                    scale = max_edge / float(max(width, height))
                    display = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
                encoded, jpeg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 78])
                if not encoded:
                    raise RuntimeError("JPEG 预览帧编码失败")

                now = time.monotonic()
                self._frame_times.append(now)
                if len(self._frame_times) > 1:
                    span = self._frame_times[-1] - self._frame_times[0]
                    self._fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0
                self._width, self._height = width, height
                self._decoder = capture.decoder_name
                with self._condition:
                    self._jpeg = jpeg.tobytes()
                    self._sequence += 1
                    self._status = "running"
                    self._condition.notify_all()
        except Exception as exc:
            # Do not include direct_uri in logs or API errors; it contains camera credentials.
            self._error = f"{type(exc).__name__}: {_redact_error(str(exc), self._direct_uri)}"
            self._status = "failed"
            log.error("[%s] direct GStreamer preview failed source=%s error=%s",
                      self.id, self.stream["id"], self._error)
        finally:
            if capture is not None:
                capture.release()
            self._capture = None
            self._ended_at = time.time()
            if self._stop.is_set() and self._status != "failed":
                self._status = "stopped"
            with self._condition:
                self._condition.notify_all()

    def status(self) -> dict:
        return {
            "id": self.id,
            "stream_id": self.stream["id"],
            "name": self.stream["name"],
            "status": self._status,
            "error": self._error,
            "frames": self._sequence,
            "fps": round(self._fps, 1),
            "width": self._width,
            "height": self._height,
            "decoder": self._decoder,
            "backend": "GSTREAMER",
        }

    def wait_frame(self, after_sequence: int, timeout: float = 3.0):
        with self._condition:
            if self._sequence <= after_sequence and self._status not in ("failed", "stopped"):
                self._condition.wait(timeout)
            return self._sequence, self._jpeg, self._status in ("failed", "stopped")

    def stop(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=config.VIDEO_READ_TIMEOUT_MSEC / 1000 + 1)


def start_session(stream_id: str) -> dict:
    streams = {item["id"]: item for item in list_streams()}
    stream = streams.get(stream_id)
    if not stream:
        raise KeyError("摄像机流不存在")
    direct_uri = _direct_uri(stream_id)
    with _sessions_lock:
        now = time.time()
        expired = [sid for sid, session in _sessions.items()
                   if session._status in ("failed", "stopped") and now - (session._ended_at or now) > 60]
        for sid in expired:
            _sessions.pop(sid, None)
        active = sum(session._status in ("connecting", "running") for session in _sessions.values())
        if active >= _MAX_SESSIONS:
            raise RuntimeError("直连硬解测试最多同时开启 4 路")
        session = DecodeTestSession(stream, direct_uri)
        _sessions[session.id] = session
        session.start()
    return session.status()


def get_session(session_id: str):
    with _sessions_lock:
        return _sessions.get(session_id)


def stop_session(session_id: str) -> bool:
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
    if session is None:
        return False
    session.stop()
    return True


def stop_all():
    with _sessions_lock:
        sessions = list(_sessions.values())
        _sessions.clear()
    for session in sessions:
        session.stop()
