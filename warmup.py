"""小模型常驻预热：web 启动后把刀具 / 人体 / 斗殴（X3D）模型加载并预热到常驻内存。

目的：避免每次新建分析任务时的 ~10 秒懒加载延迟。
预热在后台线程执行，不阻塞 web 启动；会先等 4B vLLM 就绪再开始，避免抢占显存。
"""
import json
import logging
import time
import urllib.error
import urllib.request

import config

log = logging.getLogger("traffic.warmup")

_warmed = False


def _wait_for_vlm(timeout: float = 240.0) -> bool:
    """等 4B vLLM 的 /v1/models 可用，避免预热和模型加载抢显存。"""
    if not config.VLM_ENABLED:
        return False
    url = config.VLM_BASE_URL.rstrip("/") + "/models"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except (OSError, urllib.error.URLError, ValueError):
            pass
        time.sleep(5)
    return False


def warm_small_models(knife_model: str = "trained-u8", confidence: float = 0.4, tiled: bool = True) -> dict:
    """加载并预热三个小模型，返回各自耗时（秒）。失败不抛出，只记录日志。"""
    global _warmed
    if _warmed:
        return {}

    from gpu_scheduler import hub

    started = time.monotonic()
    if not _wait_for_vlm():
        log.warning("小模型预热：等待 VLM 就绪超时，仍然继续预热")

    h = hub()
    result = {}
    for name, load in (
        ("knife", lambda: h.knife(knife_model, confidence, tiled)),
        ("people", h.people),
        ("fight", h.fight),
    ):
        tick = time.monotonic()
        try:
            model = load()
            h.warm(name, model)
            result[name] = round(time.monotonic() - tick, 2)
            log.info("小模型常驻：%s 就绪（%.1fs）", name, result[name])
        except Exception as exc:  # noqa: BLE001
            result[name] = None
            log.warning("小模型常驻：%s 预热失败：%s", name, exc)

    _warmed = True
    log.info("小模型常驻预热完成：总耗时 %.1fs，明细 %s", time.monotonic() - started, json.dumps(result, ensure_ascii=False))
    return result
