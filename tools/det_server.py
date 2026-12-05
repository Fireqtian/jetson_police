"""系统 Python 3.12 的小模型推理服务（TensorRT 11 + CUDA）。

由应用进程（conda py3.10）通过 stdin/stdout 管道调用：
  请求: header_len(4B BE) + JSON + payload_len(4B BE) + JPEG
  响应: len(4B BE) + JSON {detections, metrics} 或 {error}

用 --selftest 可直接在命令行验证引擎与推理。
"""
import json
import os
import struct
import sys
import threading
import types

import cv2
import numpy as np

REPO = os.environ.get("QJW_REPO", "/home/myjz/qjw/jetson_police")
sys.path.insert(0, REPO)


def _install_torch_stub():
    try:
        import torch  # noqa: F401
        return
    except Exception:
        pass
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class _Module:
        def __init__(self, *args, **kwargs):
            pass

    class _Opaque:
        def __init__(self, *args, **kwargs):
            pass

    nn.Module = _Module
    nn.Sequential = _Opaque
    nn.Dropout = _Opaque
    nn.Linear = _Opaque
    torch.nn = nn
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, Stream=_Opaque,
                                       stream=lambda *a, **k: None)
    torch.uint8, torch.float32, torch.float16 = np.uint8, np.float32, np.float16
    torch.from_numpy = lambda a: a
    torch.empty = lambda *a, **k: np.empty(a[0] if a else (), np.float32)

    def _passthrough(*args, **kwargs):
        def wrap(func):
            return func
        return wrap

    torch.inference_mode = _passthrough
    torch.no_grad = _passthrough
    torch.nn.functional = nn
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn


_install_torch_stub()

import tensorrt as trt  # noqa: E402
import stream_models as sm  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402

MODELS = {
    "knife": {
        "onnx": "models/knife-yolov8n-u8/model.onnx",
        "engine": "knife-yolov8n-u8.plan",
        "label": "knife",
        "source": "knife-yolov8n-u8",
        "input_dtype": np.uint8,
        "output_dtype": np.float16,
        "planes": 5,
        "classes": {0: "knife"},
        "batch": 8,
    },
    "people": {
        "onnx": "models/people-yolov8n.onnx",
        "engine": "people-yolov8n.plan",
        "label": "person",
        "source": "people-yolov8n",
        "input_dtype": np.float32,
        "output_dtype": np.float32,
        "planes": 84,
        "classes": sm.COCO_CLASSES,
        "batch": 1,
    },
}


def _unwrap(result):
    return result[0] if isinstance(result, tuple) else result


def _check(result, what):
    err = _unwrap(result)
    if err is not None and int(err) != 0:
        raise RuntimeError("%s 失败: %s" % (what, err))
    return result


class _StderrLogger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)

    def log(self, severity, message):
        print("[TRT] %s" % message, file=sys.stderr, flush=True)


class CudaContext:
    _instance = None

    def __init__(self):
        _check(cuda.cuInit(0), "cuInit")
        retained = _check(cuda.cuDevicePrimaryCtxRetain(0), "cuDevicePrimaryCtxRetain")
        self.ctx = retained[1]
        _check(cuda.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = CudaContext()
        return cls._instance

    def alloc(self, nbytes):
        return _check(cuda.cuMemAlloc(nbytes), "cuMemAlloc")[1]

    def htod(self, device, array):
        _check(cuda.cuMemcpyHtoD(device, array.ctypes.data, array.nbytes), "cuMemcpyHtoD")

    def dtoh(self, array, device):
        _check(cuda.cuMemcpyDtoH(array.ctypes.data, device, array.nbytes), "cuMemcpyDtoH")

    def sync(self):
        _check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")


class TrtDetector(sm.YoloDetector):
    """复用 YoloDetector 的切块/解码/NMS，仅把推理换成 TensorRT 11（cuda-python 搬数据）。"""

    def __init__(self, spec, engine_dir, confidence, tiled):
        self.spec = spec
        self.engine_path = os.path.join(engine_dir, spec["engine"])
        if not os.path.isfile(self.engine_path):
            raise FileNotFoundError(self.engine_path)
        self.dtype = spec["input_dtype"]
        self.output_dtype = spec["output_dtype"]
        self.planes = spec["planes"]
        self.batch_capacity = spec["batch"]
        self.dynamic_batch = spec["batch"] > 1
        self.classes = spec["classes"]
        self.label = spec["label"]
        self.target_id = next(index for index, name in self.classes.items() if name == self.label)
        self.confidence = float(confidence)
        self.tiled = bool(tiled)
        self.tile_size, self.tile_stride = 640, 480
        self.source = spec["source"]
        self.backend = "tensorrt-cuda:0"
        self.last_metrics = {}
        self.lock = threading.Lock()
        self.view_shape, self.host_dtype = (640, 640, 3), np.uint8

        self._runtime = trt.Runtime(_StderrLogger())
        with open(self.engine_path, "rb") as handle:
            self._engine = self._runtime.deserialize_cuda_engine(handle.read())
        if self._engine is None:
            raise RuntimeError("无法反序列化引擎: %s" % self.engine_path)
        self._context = self._engine.create_execution_context()
        inputs, outputs = [], []
        for index in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(index)
            (inputs if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else outputs).append(name)
        self.input_name, self.output_name = inputs[0], outputs[0]

        self.cuda = CudaContext.get()
        self._input_dev = self.cuda.alloc(self.batch_capacity * 3 * 640 * 640 * np.dtype(self.dtype).itemsize)
        self._output_host = np.zeros((self.batch_capacity, self.planes, 8400), dtype=self.output_dtype)
        self._output_dev = self.cuda.alloc(self._output_host.nbytes)
        self.info = {"engine_path": self.engine_path, "backend": self.backend,
                     "input": self.input_name, "output": self.output_name,
                     "planes": self.planes, "batch": self.batch_capacity}

    def _prepare(self, bgr, canvas, offset, native=False):
        h, w = bgr.shape[:2]
        scale = 1.0 if native else 640 / max(h, w)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (640 - rw) // 2, (640 - rh) // 2
        if rw != 640 or rh != 640:
            canvas.fill(114)
        target = canvas[top:top + rh, left:left + rw]
        if (rw, rh) == (w, h):
            target[:] = bgr
        else:
            cv2.resize(bgr, (rw, rh), dst=target, interpolation=cv2.INTER_LINEAR)
        return h, w, rh, rw, top, left, offset, native

    def _candidates(self, tensor, confidence):
        count = len(tensor)
        with self.lock:
            rgb = np.ascontiguousarray(tensor[:count].transpose(0, 3, 1, 2)[:, ::-1])
            host = rgb if self.dtype == np.uint8 else np.ascontiguousarray(rgb, dtype=np.float32) * np.float32(1 / 255.)
            self.cuda.htod(self._input_dev, host)
            self._context.set_input_shape(self.input_name, (count, 3, 640, 640))
            shape = tuple(self._context.get_tensor_shape(self.output_name))
            if shape != (count, self.planes, 8400):
                raise RuntimeError("TensorRT 输出形状异常: %s" % (shape,))
            self._context.set_tensor_address(self.input_name, self._input_dev)
            self._context.set_tensor_address(self.output_name, self._output_dev)
            if not self._context.execute_async_v3(0):
                raise RuntimeError("TensorRT 执行失败")
            self.cuda.sync()
            out = self._output_host[:count]
            self.cuda.dtoh(out, self._output_dev)

        output = out.astype(np.float64)
        if not np.isfinite(output).all() or (output[:, 2:4, :] < 0).any():
            raise ValueError("Invalid raw YOLO output: nonfinite or negative sizes")
        classes = output[:, 4:, :]
        if classes.shape[1] == 1:
            scores = classes[:, 0, :]
            selected = scores >= confidence
        else:
            winners = classes.argmax(axis=1)
            scores = classes.max(axis=1)
            selected = (winners == self.target_id) & (scores >= confidence)
        views, anchors = np.nonzero(selected)
        boxes = output[views, :4, anchors]
        picked = scores[views, anchors]
        return [(boxes[views == index], picked[views == index]) for index in range(count)]


class DetectorPool:
    def __init__(self, engine_dir=None):
        self.engine_dir = engine_dir or os.environ.get(
            "TRAFFIC_TRT_ENGINE_DIR", "/home/myjz/qjw/runtime/data/engines")
        self._models = {}
        self._lock = threading.Lock()

    def get(self, name, confidence, tiled):
        key = (name, round(float(confidence), 4), bool(tiled))
        with self._lock:
            model = self._models.get(key)
            if model is None:
                model = TrtDetector(MODELS[name], self.engine_dir, confidence, tiled)
                self._models[key] = model
            return model

    def warmup(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for name, confidence in (("knife", 0.4), ("people", 0.3)):
            self.get(name, confidence, True).detect(frame)


def _read_exact(stream, count):
    chunks, remain = [], count
    while remain > 0:
        chunk = stream.read(remain)
        if not chunk:
            return None
        chunks.append(chunk)
        remain -= len(chunk)
    return b"".join(chunks)


def serve(pool):
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        head = _read_exact(stdin, 4)
        if head is None:
            return 0
        header = _read_exact(stdin, struct.unpack(">i", head)[0])
        if header is None:
            return 0
        length = _read_exact(stdin, 4)
        if length is None:
            return 0
        body_len = struct.unpack(">i", length)[0]
        payload = _read_exact(stdin, body_len) if body_len > 0 else b""
        if payload is None:
            return 0
        try:
            request = json.loads(header.decode("utf-8"))
            if request.get("format", "bgr") == "jpeg":
                frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            else:
                height, width = int(request["height"]), int(request["width"])
                frame = np.frombuffer(payload, np.uint8).reshape(height, width, 3).copy()
            if frame is None:
                raise ValueError("无法解码输入帧")
            model = pool.get(request["model"], request.get("confidence", 0.4), request.get("tiled", True))
            detections, metrics = model.detect_with_metrics(
                frame, request.get("confidence"), request.get("tiled"),
                [tuple(region) for region in request.get("zoom_regions") or ()],
                request.get("zoom_confidence"), request.get("max_views"), request.get("tile_cursor", 0))
            response = {"detections": detections, "metrics": metrics}
        except Exception as error:  # noqa: BLE001
            response = {"error": "%s: %s" % (type(error).__name__, error)}
        blob = json.dumps(response, ensure_ascii=False).encode("utf-8")
        stdout.write(struct.pack(">i", len(blob)) + blob)
        stdout.flush()


def selftest():
    import time
    engine_dir = sys.argv[2] if len(sys.argv) > 2 else None
    pool = DetectorPool(engine_dir)
    pool.warmup()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for name, conf in (("knife", 0.4), ("people", 0.3)):
        model = pool.get(name, conf, True)
        detections, metrics = model.detect_with_metrics(frame, conf, True)
        started = time.perf_counter()
        for _ in range(10):
            detections, metrics = model.detect_with_metrics(frame, conf, True)
        elapsed = (time.perf_counter() - started) / 10 * 1000
        print("%s: %.1f ms/帧 dets=%d views=%s backend=%s" % (
            name, elapsed, len(detections), metrics.get("view_count"), metrics.get("backend")))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    pool = DetectorPool()
    pool.get("knife", 0.4, True)
    pool.get("people", 0.3, True)
    print("ready", flush=True)
    sys.exit(serve(pool))
