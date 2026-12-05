#!/usr/bin/env python3
'''用系统 python3 的 GStreamer 做硬件解码，把 BGR 帧通过 stdout 交给应用进程。

用法: gst_reader.py <rtsp/文件 url>
输出: 第一行 JSON 头 {width,height,fps,decoder}，之后每帧 <d 时间戳(秒) + w*h*3 字节 BGR。
'''
import json
import struct
import sys

import gi
import numpy as np

gi.require_version('Gst', '1.0')
gi.require_version('GstVideo', '1.0')
from gi.repository import Gst, GstVideo  # noqa: E402

READ_TIMEOUT_SEC = 5
DECODERS = {'nvv4l2decoder', 'avdec_h264', 'avdec_h265', 'avdec_mpeg4'}


def build_pipeline(url: str) -> str:
    quoted = url
    if url.lower().startswith('rtsp://'):
        return ('rtspsrc location="%s" latency=200 protocols=tcp tcp-timeout=5000000 ! '
                'decodebin name=video_decoder ! nvvidconv ! video/x-raw,format=BGRx ! '
                'videoconvert ! video/x-raw,format=BGR ! '
                'appsink name=video_sink drop=true max-buffers=1 sync=false' % quoted)
    return ('uridecodebin uri="%s" ! nvvidconv ! video/x-raw,format=BGRx ! '
            'videoconvert ! video/x-raw,format=BGR ! '
            'appsink name=video_sink drop=true max-buffers=1 sync=false' % quoted)


def main() -> int:
    url = sys.argv[1]
    out = sys.stdout.buffer
    Gst.init(None)
    pipeline = Gst.parse_launch(build_pipeline(url))
    sink = pipeline.get_by_name('video_sink')
    decoders = set()

    def on_child(_parent, child, _name):
        try:
            factory = child.get_factory()
            name = factory.get_name() if factory else ''
            if name in DECODERS:
                decoders.add(name)
            if child.find_property('child-added') is not None:
                child.connect('child-added', on_child)
        except Exception:
            pass

    decoder = pipeline.get_by_name('video_decoder')
    if decoder is not None:
        decoder.connect('child-added', on_child)
    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        print('pipeline failed to start', file=sys.stderr)
        return 2

    header_sent = False
    try:
        while True:
            sample = sink.emit('try-pull-sample', READ_TIMEOUT_SEC * Gst.SECOND)
            if sample is None:
                message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if message is not None and message.type == Gst.MessageType.ERROR:
                    error, _debug = message.parse_error()
                    print('gst error: %s' % error.message, file=sys.stderr)
                return 0
            caps = sample.get_caps()
            structure = caps.get_structure(0)
            width = int(structure.get_value('width'))
            height = int(structure.get_value('height'))
            fps = 0.0
            try:
                fraction = structure.get_value('framerate')
                fps = float(fraction.num) / max(1.0, float(fraction.denom))
            except (AttributeError, TypeError, ValueError, ZeroDivisionError):
                pass
            buffer = sample.get_buffer()
            pts = 0.0
            if buffer.pts != Gst.CLOCK_TIME_NONE:
                pts = float(buffer.pts) / Gst.SECOND
            ok, mapped = buffer.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                info = GstVideo.VideoInfo.new_from_caps(caps)
                stride = int(info.stride[0])
                offset = int(info.offset[0])
                rows = np.ndarray((height, stride), dtype=np.uint8, buffer=mapped.data, offset=offset)
                frame = rows[:, :width * 3].reshape(height, width, 3).copy()
            finally:
                buffer.unmap(mapped)
            if not header_sent:
                meta = {'width': width, 'height': height, 'fps': fps,
                        'decoder': ','.join(sorted(decoders)) or 'unknown'}
                out.write(json.dumps(meta).encode('utf-8') + b'\n')
                out.flush()
                header_sent = True
            out.write(struct.pack('<d', pts))
            out.write(frame.tobytes())
            out.flush()
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    finally:
        pipeline.set_state(Gst.State.NULL)


if __name__ == '__main__':
    sys.exit(main())
