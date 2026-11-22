"""Uniform AV1 Video Encoder (`libsvtav1` in MP4 container) for `popup_engine`.

Replaces legacy 256-color GIF outputs with crisp, full-color, web-streamable AV1 MP4 videos
(YUV 4:2:0, faststart moov atom, hardware-decodable across modern browsers & players).
"""

from typing import List
import av
import numpy as np


def encode_av1_video(
    frames: List[np.ndarray],
    out_path: str,
    fps: int = 12,
    crf: int = 28,
    preset: int = 8,
) -> dict:
    """Encode a list of RGB uint8 NumPy arrays into an AV1 MP4 video via `libsvtav1`."""
    if not frames:
        raise ValueError("Cannot encode AV1 video from an empty frame list.")
    h, w, _ = frames[0].shape
    # AV1 YUV420p requires even width & height
    w_even = w - (w % 2)
    h_even = h - (h % 2)

    with av.open(out_path, mode="w", format="mp4", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libsvtav1", rate=fps)
        stream.width = w_even
        stream.height = h_even
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": str(preset)}

        for arr in frames:
            rgb = np.ascontiguousarray(arr[:h_even, :w_even, :3], dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return {
        "path": out_path,
        "codec": "av1",
        "encoder": "libsvtav1",
        "width": w_even,
        "height": h_even,
        "fps": fps,
        "frames": len(frames),
    }
