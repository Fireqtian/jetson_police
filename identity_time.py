"""Sampling and tracker lifetimes expressed in source time, not source frame IDs."""
import math


def effective_fps(source_fps, requested_fps=8):
    if not math.isfinite(source_fps) or not 0 < source_fps <= 240:
        raise ValueError('录像帧率无效')
    if isinstance(requested_fps, bool) or not math.isfinite(requested_fps) or not 0 <= requested_fps <= 240:
        raise ValueError('检测帧率须为 0–240；0 表示原视频帧率')
    return source_fps if requested_fps == 0 else min(source_fps, requested_fps)


def duration_frames(seconds, fps):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('历史保留时间须为正数')
    return max(1, math.ceil(seconds * fps - 1e-9))
