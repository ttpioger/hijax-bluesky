"""Pictures, flight files and videos. Optional.

    from hijax_bluesky.render import Recorder, save_video

    env = Recorder(gym.make("MergeEnv-v0"))             # also a PettingZoo environment of this package
    ... the normal loop ...
    env.save("flights.zip")
    save_video("flights.zip", "flight.mp4", flight=0)   # .mp4 or .gif

- ``Recorder(env)``: keeps each flight of an environment. The flights do not change.
- ``save_flights``, ``FlightFile``, ``Flight``: the flight file (``flight``).
- ``save_video``: a flight as MP4 or GIF. ``python -m hijax_bluesky.render`` does the same.
- ``flight_env``, ``fly_again``: fly a recorded flight again. Only these two and ``Recorder`` need JAX.

Packages: ``render`` (Pillow) for pictures and GIF, ``window`` (+ pygame-ce) for
``render_mode="human"``, ``video`` (+ imageio-ffmpeg) for MP4. This module imports none of them, and not JAX.
"""

import importlib

_WHERE = {"Flight": "flight", "FlightFile": "flight", "FlightFileError": "flight", "save_flights": "flight",
          "Recorder": "fly", "flight_env": "fly", "fly_again": "fly", "save_video": "video"}
_EXTRAS = {"PIL": ("Pillow", "render"), "pygame": ("pygame-ce", "window"), "imageio_ffmpeg": ("imageio-ffmpeg", "video")}

__all__ = [*_WHERE, "need"]


def __getattr__(name):
    if name in _WHERE:
        return getattr(importlib.import_module(f"{__name__}.{_WHERE[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def need(module):
    """Import an optional package, or give an error that names the extra to install."""
    package, extra = _EXTRAS[module]
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"This needs the package {package}, which is not installed. Install the extra "
                          f"{extra!r}: pip install \"hijax-bluesky[{extra}]\".") from error
