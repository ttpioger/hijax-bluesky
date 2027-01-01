"""The values of one state that a picture and a flight file need. This module needs no package."""

from typing import NamedTuple


class Frame(NamedTuple):
    """One moment of a flight. ``Task.frame`` gives it, ``render.scene`` draws it.

    N: the aircraft rows of the task, W: the waypoints that can be reached (0 in a task without them).
    Many moments are one ``Frame`` too: each array then has a leading axis.
    """

    lat: object        # [N] deg
    lon: object        # [N] deg
    hdg: object        # [N] deg
    tas: object        # [N] m/s
    alt: object        # [N] m
    alive: object      # [N] bool, the aircraft is in the picture
    intrusion: object  # [N] bool, drawn in the colour of an intrusion
    reached: object    # [W] bool, drawn as a reached waypoint
