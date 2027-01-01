"""A flight as MP4 (extra ``video``) or GIF (extra ``render``), on a computer with or without a screen. No JAX."""

import os

import numpy as np

from . import need, scene
from .flight import Flight, FlightFile


def times(n, speed, fps):
    """Give the index of each picture of a video: ``speed`` updates per second, ``fps`` pictures per second.

    The first and the last picture of the flight are always in the video.
    """
    index = np.floor(np.arange(0, (n - 1) * fps / speed + 1e-9) * speed / fps + 1e-9).astype(int)
    return index.tolist() + ([] if index[-1] == n - 1 else [n - 1])


def save_video(source, out, flight=0, speed=scene.PICTURES_PER_SECOND, fps=None):
    """Write a flight as a video. Give the number of pictures in it.

    source: a flight file, or a ``Flight``. out: a name that ends in ``.mp4`` or ``.gif``. flight: the number of
    the flight in the file. speed: simulator updates per second of video (120, as the window). fps: pictures per
    second (MP4: 30, GIF: 25). With ``fps=speed`` each update has its picture. The times of a GIF are
    multiples of 0.01 s: the pictures per second become the nearest of 50, 33.3, 25, 20 ..., and the speed stays.
    """
    out = os.fspath(out)
    kind = os.path.splitext(out)[1].lower()
    if kind not in (".mp4", ".gif"):
        raise ValueError(f"The name of the video is {out!r}. It must end in .mp4 or .gif.")
    fps = (30 if kind == ".mp4" else 25) if fps is None else fps
    if not speed > 0 or not fps > 0:
        raise ValueError("speed and fps must be more than 0.")
    write = _mp4 if kind == ".mp4" else _gif
    need("PIL")                                       # before ffmpeg starts and makes a file
    if kind == ".mp4":
        need("imageio_ffmpeg")
    if not isinstance(source, Flight):
        source = FlightFile(source)[flight]
    return write(source, out, speed, fps)


def _gif(flight, out, speed, fps):
    hundredths = max(2, round(100 / fps))             # programs show a time of 0.01 s as 0.1 s
    index = times(len(flight), speed, 100 / hundredths)
    images = (flight.image(k) for k in index)
    next(images).save(out, save_all=True, append_images=images, duration=10 * hundredths, loop=0)
    return len(index)


def _mp4(flight, out, speed, fps):
    index = times(len(flight), speed, fps)
    writer = need("imageio_ffmpeg").write_frames(out, scene.size(flight.task), fps=fps, macro_block_size=2,
                                                 ffmpeg_log_level="error")
    writer.send(None)
    try:
        for k in index:
            writer.send(flight.image(k).tobytes())
    finally:
        writer.close()
    return len(index)
