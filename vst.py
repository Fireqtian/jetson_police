"""Resolve registered camera RTSP URLs to VST's RTSP proxy URLs."""
import json
import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen


API_BASE = os.getenv("VST_API_BASE_URL", "http://127.0.0.1:30000/api/v1").rstrip("/")
_lock = threading.Lock()
_cache_until = 0.0
_streams_by_camera = {}


class VSTResolutionError(RuntimeError):
    pass


def _fetch_map():
    global _cache_until, _streams_by_camera
    with _lock:
        if time.monotonic() < _cache_until:
            return _streams_by_camera
        try:
            with urlopen(API_BASE + "/sensor/list", timeout=3) as response:
                sensors = json.load(response)
            with urlopen(API_BASE + "/live/streams", timeout=3) as response:
                groups = json.load(response)
        except (OSError, ValueError, HTTPError, URLError) as exc:
            _cache_until = time.monotonic() + 2
            raise VSTResolutionError("无法查询 VST 摄像机目录") from exc

        streams = {}
        for group in groups if isinstance(groups, list) else []:
            if not isinstance(group, dict):
                continue
            for sensor_id, entries in group.items():
                for entry in entries if isinstance(entries, list) else []:
                    if isinstance(entry, dict) and entry.get("url"):
                        streams[str(sensor_id)] = entry

        mapping = {}
        for sensor in sensors if isinstance(sensors, list) else []:
            if not isinstance(sensor, dict):
                continue
            sensor_id = str(sensor.get("sensorId") or "")
            stream = streams.get(sensor_id)
            host = str(sensor.get("sensorIp") or "").split(":", 1)[0]
            name = str(sensor.get("name") or "")
            if not host or not stream or not name.startswith("摄像机"):
                continue
            channel = "main" if name.endswith("主码流") else "sub" if name.endswith("子码流") else None
            if channel:
                mapping[(host, channel)] = str(stream["url"])
        _streams_by_camera = mapping
        _cache_until = time.monotonic() + 10
        return mapping


def resolve_stream_uri(uri: str) -> str:
    """Route RTSP camera inputs through VST; leave non-camera inputs untouched."""
    value = str(uri or "").strip()
    parsed = urlsplit(value)
    if parsed.scheme.lower() != "rtsp":
        return value
    host = parsed.hostname
    mapping = _fetch_map()
    # 未登记到 VST 的第三方 RTSP 源（如本机虚拟流）直接透传，不强制走 VST 代理。
    known_hosts = {key[0] for key in mapping}
    if host not in known_hosts:
        return value
    # Only accept the proxy route when its host is one VST advertised itself.
    if parsed.path.startswith("/live/") and any(
        urlsplit(proxy).hostname == host for proxy in mapping.values()
    ):
        return value
    path = (parsed.path or "").lower()
    if "live0" in path or "/main" in path or "/channel/1" in path or "/channels/101" in path:
        channel = "main"
    elif "live1" in path or "/sub" in path or "/channel/2" in path or "/channels/102" in path:
        channel = "sub"
    else:
        raise VSTResolutionError("RTSP 地址无法识别主/子码流，请使用已登记摄像机的主码流或子码流地址")
    proxy = mapping.get((host, channel))
    if not proxy:
        raise VSTResolutionError("该 RTSP 摄像机或码流尚未登记到 VST，无法通过 VST 接入")
    return proxy
