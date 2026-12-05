"""应用侧（conda py3.10）的远程小模型代理。

真正的推理跑在系统 python3.12 子进程里（tools/det_server.py，TensorRT 11 + CUDA）。
本模块只负责把帧送过去、把检测结果取回来，接口与 stream_models 里的检测器保持一致。
"""
import json
import logging
import os
import struct
import subprocess
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("traffic.remote_models")

_ROOT = Path(__file__).resolve().parent
_SPECS = {
    "knife": {"batch_capacity": 8, "source": "knife-yolov8n-u8", "label": "knife"},
    "people": {"batch_capacity": 1, "source": "people-yolov8n", "label": "person"},
}


def _read_exact(stream, count):
    chunks, remain = [], count
    while remain > 0:
        chunk = stream.read(remain)
        if not chunk:
            return None
        chunks.append(chunk)
        remain -= len(chunk)
    return b"".join(chunks)


class _Server:
    def __init__(self):
        self._proc = None
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()

    def _spawn(self):
        python = os.environ.get("TRAFFIC_TRT_PYTHON") or "/home/myjz/qjw/trtenv/bin/python"
        script = _ROOT / "tools" / "det_server.py"
        if not Path(python).is_file() or not script.is_file():
            raise RuntimeError("TensorRT 推理子进程不可用")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        proc = subprocess.Popen([python, str(script)], env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        ready = False
        for _ in range(20):
            line = proc.stdout.readline()
            if not line:
                break
            if line.strip() == b"ready":
                ready = True
                break
        if not ready:
            proc.kill()
            raise RuntimeError("TensorRT 推理子进程启动失败")
        return proc

    def _ensure(self):
        if self._proc is None or self._proc.poll() is not None:
            self._proc = self._spawn()
        return self._proc

    def _stop(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass

    def request(self, header, payload):
        with self._request_lock:
            for attempt in (1, 2):
                try:
                    proc = self._ensure()
                    head = json.dumps(header).encode("utf-8")
                    proc.stdin.write(struct.pack(">i", len(head)) + head)
                    proc.stdin.write(struct.pack(">i", len(payload)))
                    if payload:
                        proc.stdin.write(payload)
                    proc.stdin.flush()
                    size = _read_exact(proc.stdout, 4)
                    if size is None:
                        raise RuntimeError("推理子进程无响应")
                    body = _read_exact(proc.stdout, struct.unpack(">i", size)[0])
                    if body is None:
                        raise RuntimeError("推理子进程响应不完整")
                    return json.loads(body.decode("utf-8"))
                except Exception:
                    self._stop()
                    if attempt == 2:
                        raise
        raise RuntimeError("unreachable")

    def close(self):
        with self._lock:
            self._stop()


_SERVER = _Server()


class RemoteDetector:
    """把调用转发给系统 python 的 TensorRT 推理服务。"""

    def __init__(self, name, confidence, tiled):
        spec = _SPECS[name]
        self.name = name
        self.confidence = float(confidence)
        self.tiled = bool(tiled)
        self.batch_capacity = int(spec["batch_capacity"])
        self.source = spec["source"]
        self.label = spec["label"]
        self.backend = "tensorrt-subprocess-cuda:0"
        self.last_metrics = {}
        self.lock = threading.RLock()
        self.info = {"backend": self.backend, "source": self.source, "label": self.label,
                     "batch_capacity": self.batch_capacity, "tiled": self.tiled}

    def detect_with_metrics(self, bgr, confidence=None, tiled=None, zoom_regions=(),
                            zoom_confidence=None, max_views=None, tile_cursor=0):
        if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3:
            raise ValueError("输入必须为 uint8 BGR 图像")
        header = {
            "model": self.name,
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "confidence": float(self.confidence if confidence is None else confidence),
            "tiled": bool(self.tiled if tiled is None else tiled),
            "zoom_regions": [[float(v) for v in region] for region in zoom_regions or ()],
            "zoom_confidence": None if zoom_confidence is None else float(zoom_confidence),
            "max_views": None if max_views is None else int(max_views),
            "tile_cursor": int(tile_cursor),
        }
        with self.lock:
            response = _SERVER.request(header, np.ascontiguousarray(bgr).tobytes())
        if response.get("error"):
            raise RuntimeError(response["error"])
        self.last_metrics = response.get("metrics") or {}
        return response.get("detections") or [], self.last_metrics

    def detect(self, bgr, confidence=None, tiled=None):
        detections, _metrics = self.detect_with_metrics(bgr, confidence, tiled)
        return detections


def enabled():
    if os.environ.get("TRAFFIC_TRT_SERVER", "1").lower() not in ("1", "true", "yes"):
        return False
    return os.environ.get("TRAFFIC_TRT_PYTHON", "/home/myjz/qjw/trtenv/bin/python") is not None


def make(name, confidence, tiled):
    return RemoteDetector(name, confidence, tiled)


def shutdown():
    _SERVER.close()
