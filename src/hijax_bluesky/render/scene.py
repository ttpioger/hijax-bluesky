"""From a ``Frame`` to the shapes of its picture. NumPy only.

Mirror of the drawing code of BlueSky Gym: the projections and drawing functions of
``core/rendering.py`` and the ``_render_frame`` of each environment (MIT License, Copyright (c) 2025
TU Delft, see ``LICENSE.MIT``). Each function gives the same shapes, in the same order, with the same
colours, widths and pixel positions. It also copies the peculiar points of these pictures (D69):

- sector_cr_ma: north is to the right and east is up. The circles have half the intrusion distance as radius.
- vertical_cr, side view: the own aircraft is at its altitude of the update before.
- plan_waypoint and horizontal_cr: a reached waypoint becomes grey in the next decision.
- merge: the ring of the fix is 10 km, but the capture rule uses 10 NM. The ring never becomes grey.
- sector_cr (single agent): no waypoint in the picture.
"""

from typing import NamedTuple

import numpy as np

NM2KM = 1.852
DEG2KM = 111.32

SKY_BLUE = (135, 206, 235)       # the background of each picture
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (80, 80, 80)
LIGHT_GRAY = (155, 155, 155)
CRIMSON = (220, 20, 60)
OLIVE_GREEN = (154, 205, 50)
SLATE_GRAY = (119, 136, 153)
BRIGHT_GREEN = (3, 252, 11)
RED_ORANGE = (235, 52, 52)
RED = (255, 0, 0)

PICTURES_PER_SECOND = 120        # of the window of the reference

RWY_LAT, RWY_LON = 52, 4                                        # descent and vertical_cr
CENTER = (51.990426702297746, 4.376124857109851)                # both sector_cr
MERGE_RWY = (52.36239301495972, 4.713195734579777)
MERGE_FIX = (MERGE_RWY[0], MERGE_RWY[1] + (200 / 60) / np.cos(np.radians(MERGE_RWY[0])))


class Shape(NamedTuple):
    kind: str        # "line", "circle", "polygon" or "rect"
    color: tuple     # (red, green, blue)
    width: int       # pixels of the line. 0: filled
    values: tuple    # line: x1, y1, x2, y2. circle: x, y, radius. polygon: x, y of each corner.
                     # rect: x, y, width, height. Pixels, y goes down
    clip: tuple      # (x, y, width, height), or None. Nothing is drawn outside it


class Canvas:
    """Collects shapes. Its methods have the arguments of the ``pygame.draw`` functions."""

    def __init__(self):
        self.shapes, self.region = [], None

    def _add(self, kind, color, width, values):
        self.shapes.append(Shape(kind, color, width, tuple(float(v) for v in values), self.region))

    def line(self, color, start, end, width=1):
        self._add("line", color, width, (*start, *end))

    def circle(self, color, center, radius, width=0):
        self._add("circle", color, width, (*center, radius))

    def polygon(self, color, points, width=0):
        self._add("polygon", color, width, [v for p in points for v in p])

    def rect(self, color, box, width=0):
        self._add("rect", color, width, box)


# ---------------------------------------------------------------------------
# core/rendering.py
# ---------------------------------------------------------------------------
class View:
    """The region of a projection."""

    def clip(self, canvas):
        canvas.region = self.viewport

    def unclip(self, canvas):
        """Remove the clip region and draw a border around it."""
        canvas.region = None
        canvas.rect(WHITE, self.viewport, width=1)


class TopDownProjection(View):
    """North up, east right, flat earth. ``max_distance`` [km] is the width of the picture."""

    def __init__(self, max_distance, ref_lat, ref_lon, viewport):
        self.viewport, self.ref_lat, self.ref_lon = viewport, ref_lat, ref_lon
        self._cos_ref_lat = np.cos(np.deg2rad(ref_lat))
        x_off, y_off, w, h = viewport
        self.center = (x_off + w / 2, y_off + h / 2)
        self.px_per_km = w / max_distance

    def project(self, lat, lon):
        dx_km = (lon - self.ref_lon) * self._cos_ref_lat * DEG2KM
        dy_km = (lat - self.ref_lat) * DEG2KM
        return (self.center[0] + dx_km * self.px_per_km,
                self.center[1] - dy_km * self.px_per_km)

    def direction(self, heading_deg, length_km):
        heading_rad = np.deg2rad(heading_deg)
        px = length_km * self.px_per_km
        return np.sin(heading_rad) * px, -np.cos(heading_rad) * px

    def scale(self, km):
        return km * self.px_per_km


class SideProfileProjection(View):
    """Distance to the right, altitude up. ``x_offset`` [km] moves the origin."""

    def __init__(self, max_distance, max_altitude, viewport, x_offset=25, ground_height=50):
        self.viewport, self.max_distance, self.max_altitude = viewport, max_distance, max_altitude
        self.x_offset, self.ground_height = x_offset, ground_height
        self._x_off, self._y_off, self._w, self._h = viewport

    def project(self, distance_km, altitude):
        x = ((distance_km + self.x_offset) / self.max_distance) * self._w + self._x_off
        return x, self.altitude_to_y(altitude)

    def altitude_to_y(self, altitude):
        return (1.0 - altitude / self.max_altitude) * (self._h - self.ground_height) + self._y_off

    def scale_horizontal(self, km):
        return (km / self.max_distance) * self._w

    def scale_vertical(self, altitude_units):
        return (altitude_units / self.max_altitude) * (self._h - self.ground_height)


def draw_aircraft(canvas, x, y, heading_deg, body_km, heading_km, projection, color=BLACK, body_width=4):
    """The body: a line with its middle at (x, y). The heading: a thin line from (x, y)."""
    bdx, bdy = projection.direction(heading_deg, body_km)
    canvas.line(color, (x - bdx / 2, y - bdy / 2), (x + bdx / 2, y + bdy / 2), width=body_width)
    hdx, hdy = projection.direction(heading_deg, heading_km)
    canvas.line(color, (x, y), (x + hdx, y + hdy), width=1)


def draw_intruder(canvas, x, y, heading_deg, projection, body_km, heading_km, safety_radius_km, in_intrusion,
                  color_safe=GRAY):
    color = CRIMSON if in_intrusion else color_safe
    draw_aircraft(canvas, x, y, heading_deg, body_km, heading_km, projection, color=color)
    canvas.circle(color, (int(x), int(y)), int(projection.scale(safety_radius_km)), width=2)


def draw_waypoint(canvas, x, y, margin_km, projection, reached=False):
    color = LIGHT_GRAY if reached else WHITE
    canvas.circle(color, (int(x), int(y)), 4)
    canvas.circle(color, (int(x), int(y)), int(projection.scale(margin_km)), width=2)


def draw_radial_line(canvas, x, y, heading_deg, length_km, projection, color, width):
    dx, dy = projection.direction(heading_deg, length_km)
    canvas.line(color, (x, y), (x + dx, y + dy), width=width)


def draw_line(canvas, x1, y1, x2, y2, color, width):
    canvas.line(color, (int(x1), int(y1)), (int(x2), int(y2)), width=width)


def draw_side_aircraft(canvas, x, y, length_px):
    draw_line(canvas, x, y, x + length_px, y, BLACK, 5)


def draw_side_intruder(canvas, x, y, length_px, projection, in_intrusion, hor_margin_km, ver_margin_alt):
    draw_side_aircraft(canvas, x, y, length_px)
    cx, color = x + length_px / 2, CRIMSON if in_intrusion else BLACK
    half_width, half_height = projection.scale_horizontal(hor_margin_km), projection.scale_vertical(ver_margin_alt)
    left, right, top, bottom = cx - half_width, cx + half_width, y - half_height, y + half_height
    canvas.line(color, (left, top), (right, top))
    canvas.line(color, (left, bottom), (right, bottom))
    canvas.line(color, (left, top), (left, bottom))
    canvas.line(color, (right, top), (right, bottom))


def draw_ground_runway_target(canvas, projection, target_alt, rwy_x):
    """The ground, the line of the target altitude and the runway, in the order of the reference."""
    x_off, y_off, w, h = projection.viewport
    canvas.rect(OLIVE_GREEN, (x_off, y_off + h - projection.ground_height, w, projection.ground_height))
    target_y = projection.altitude_to_y(target_alt)
    canvas.line(WHITE, (x_off, int(target_y)), (x_off + w, int(target_y)))
    rwy_y = projection.altitude_to_y(0)
    draw_line(canvas, rwy_x, rwy_y, rwy_x + projection.scale_horizontal(30), rwy_y, SLATE_GRAY, 3)


# ---------------------------------------------------------------------------
# bluesky/tools/geo/_geo.py
# ---------------------------------------------------------------------------
def kwikqdrdist(lata, lona, latb, lonb):
    """Bearing [deg] and distance [NM] from point a to point b."""
    dlat = np.radians(latb - lata)
    dlon = np.radians(((lonb - lona) + 180) % 360 - 180)
    cavelat = np.cos(np.radians(lata + latb) * 0.5)
    dangle = np.sqrt(dlat * dlat + dlon * dlon * cavelat * cavelat)
    return np.degrees(np.arctan2(dlon * cavelat, dlat)) % 360, 6371000.0 * dangle / 1852.0


def sector_nm(sector):
    """Give the corners of a sector [NM], north and east of ``CENTER``."""
    north = (sector[:, 0] - CENTER[0]) * 60
    return np.stack([north, (sector[:, 1] - CENTER[1]) * (60 * np.cos(np.radians(CENTER[0])))], axis=1)


def longest(points):
    """Give the longest distance between two of the points."""
    return np.sqrt(np.sum((points[:, None] - points[None, :]) ** 2, axis=-1)).max()


# ---------------------------------------------------------------------------
# the ``_render_frame`` of each environment. f: a Frame of NumPy arrays, m: ``Task.map``,
# side_alt: the altitude of the own aircraft in the side view
# ---------------------------------------------------------------------------
SQUARE = (0, 0, 512, 512)


def _descent(canvas, f, m, side_alt):
    projection = SideProfileProjection(180, 5000, (0, 0, 512, 256))
    runway_km = 200 - kwikqdrdist(RWY_LAT, RWY_LON, f.lat[0], f.lon[0])[1] * NM2KM
    draw_ground_runway_target(canvas, projection, m["target_alt"], projection.project(runway_km, 0)[0])
    draw_side_aircraft(canvas, *projection.project(0, f.alt[0]), projection.scale_horizontal(4))


def _vertical_cr(canvas, f, m, side_alt):
    top = TopDownProjection(250, *_middle(), (0, 0, 512, 256))
    side = SideProfileProjection(250, 5000, (0, 256, 512, 256))
    length_px = side.scale_horizontal(4)
    xy = [top.project(lat, lon) for lat, lon in zip(f.lat, f.lon)]

    top.clip(canvas)
    draw_aircraft(canvas, *xy[0], f.hdg[0], 8, 50, top)
    for i in range(1, len(xy)):
        draw_intruder(canvas, *xy[i], f.hdg[i], top, 3, 10, 5 * NM2KM, f.intrusion[i])
    top.unclip(canvas)

    side.clip(canvas)
    draw_ground_runway_target(canvas, side, m["target_alt"], top.project(RWY_LAT, RWY_LON)[0])
    draw_side_aircraft(canvas, xy[0][0], side.altitude_to_y(side_alt), length_px)
    for i in range(1, len(xy)):
        draw_side_intruder(canvas, xy[i][0], side.altitude_to_y(f.alt[i]), length_px, side, f.intrusion[i],
                           5 * NM2KM, 1000 * 0.3048)
    side.unclip(canvas)


def _middle():
    """Give the point 100 km west of the runway, the middle of the top view of vertical_cr."""
    lat1, lon1, a, b = np.radians(RWY_LAT), np.radians(RWY_LON), 100 / 6371, np.radians(270)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(a) + np.cos(lat1) * np.sin(a) * np.cos(b))
    lon2 = lon1 + np.arctan2(np.sin(b) * np.sin(a) * np.cos(lat1), np.cos(a) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), np.degrees(lon2)


def _waypoints(canvas, f, m, projection):
    for (lat, lon), reached in zip(m["waypoints"], f.reached):
        draw_waypoint(canvas, *projection.project(lat, lon), 5, projection, reached=reached)


def _plan_waypoint(canvas, f, m, side_alt):
    projection = TopDownProjection(200, f.lat[0], f.lon[0], SQUARE)
    draw_aircraft(canvas, *projection.center, f.hdg[0], 8, 50, projection)
    _waypoints(canvas, f, m, projection)


def _horizontal_cr(canvas, f, m, side_alt):
    projection = TopDownProjection(200, f.lat[0], f.lon[0], SQUARE)
    draw_aircraft(canvas, *projection.center, f.hdg[0], 8, 50, projection)
    for i in range(1, len(f.lat)):
        draw_intruder(canvas, *projection.project(f.lat[i], f.lon[i]), f.hdg[i], projection, 3, 10, 5 * NM2KM,
                      f.intrusion[i])
    _waypoints(canvas, f, m, projection)


def _static_obstacle(canvas, f, m, side_alt):
    projection = TopDownProjection(350, 52.0, 4.0, SQUARE)           # the start of the aircraft
    draw_aircraft(canvas, *projection.project(f.lat[0], f.lon[0]), f.hdg[0], 8, 50, projection,
                  color=RED_ORANGE, body_width=5)
    for area in m["areas"]:
        canvas.polygon(BLACK, [projection.project(lat, lon) for lat, lon in area])
    _waypoints(canvas, f, m, projection)


def _sector_cr(canvas, f, m, side_alt):
    projection = TopDownProjection(longest(sector_nm(m["sector"])) * NM2KM, *CENTER, SQUARE)
    canvas.polygon(RED, [projection.project(lat, lon) for lat, lon in m["sector"]], width=2)
    draw_aircraft(canvas, *projection.project(f.lat[0], f.lon[0]), f.hdg[0], 3, 10, projection)
    for i in np.flatnonzero(f.alive[1:]) + 1:
        draw_intruder(canvas, *projection.project(f.lat[i], f.lon[i]), f.hdg[i], projection, 2, 5, 5 * NM2KM,
                      f.intrusion[i])


def _sector_cr_ma(canvas, f, m, side_alt):
    corners = sector_nm(m["sector"])
    px_per_km = 512 / (longest(corners) * NM2KM)
    canvas.polygon(RED, [(256 + p[0] * NM2KM * px_per_km, 256 - p[1] * NM2KM * px_per_km) for p in corners], width=2)
    for i in np.flatnonzero(f.alive):
        qdr, dist = kwikqdrdist(*CENTER, f.lat[i], f.lon[i])
        x = 256 + np.cos(np.deg2rad(qdr)) * (dist * NM2KM) * px_per_km
        y = 256 - np.sin(np.deg2rad(qdr)) * (dist * NM2KM) * px_per_km
        dx, dy = np.cos(np.deg2rad(f.hdg[i])), np.sin(np.deg2rad(f.hdg[i]))
        canvas.line(BLACK, (x, y), (x + dx * 10, y - dy * 10), width=4)
        canvas.line(BLACK, (x, y), (x + dx * 20, y - dy * 20), width=1)
        canvas.circle(CRIMSON if f.intrusion[i] else GRAY, (x, y), 5.5 * NM2KM * px_per_km / 2, width=2)


def _merge(canvas, f, m, side_alt):
    projection = TopDownProjection(500, *MERGE_FIX, (0, 0, 750, 500))
    cx, cy = projection.center
    draw_waypoint(canvas, cx, cy, 10, projection)
    draw_radial_line(canvas, cx, cy, 270, 5000, projection, BLACK, 2)
    draw_radial_line(canvas, cx, cy, 270 + 135, 5000, projection, BRIGHT_GREEN, 4)
    draw_radial_line(canvas, cx, cy, 270 - 135, 5000, projection, BRIGHT_GREEN, 4)
    draw_line(canvas, cx, cy, *projection.project(*MERGE_RWY), WHITE, 4)
    draw_aircraft(canvas, *projection.project(f.lat[0], f.lon[0]), f.hdg[0], 8, 10, projection)
    for i in np.flatnonzero(f.alive[1:]) + 1:
        draw_intruder(canvas, *projection.project(f.lat[i], f.lon[i]), f.hdg[i], projection, 3, 10, 4 * NM2KM,
                      f.intrusion[i])


def _competition_map(canvas, m):
    """The sector and the areas. Gives the projection."""
    center, sector = m["center"], m["sector"]
    north = (sector[:, 0] - center[0]) * 60
    east = (sector[:, 1] - center[1]) * 60 * np.cos(np.radians(center[0]))
    projection = TopDownProjection(np.hypot(np.ptp(north), np.ptp(east)) * NM2KM * 1.1, *center, SQUARE)
    canvas.polygon(BRIGHT_GREEN, [projection.project(lat, lon) for lat, lon in sector], width=2)
    for area in m["areas"]:
        canvas.polygon(SLATE_GRAY, [projection.project(lat, lon) for lat, lon in area])
    return projection


def _competition_sa(canvas, f, m, side_alt):
    projection = _competition_map(canvas, m)
    for route in m["routes"]:
        points = [projection.project(lat, lon) for lat, lon in route]
        for a, b in zip(points[:-1], points[1:]):
            draw_line(canvas, *a, *b, LIGHT_GRAY, 1)
    for i in np.flatnonzero(f.alive[1:]) + 1:
        draw_intruder(canvas, *projection.project(f.lat[i], f.lon[i]), f.hdg[i], projection, 2, 5,
                      m["intrusion_nm"] * NM2KM, f.intrusion[i])
    draw_waypoint(canvas, *projection.project(*m["goals"][0]), m["goal_km"], projection)
    draw_aircraft(canvas, *projection.project(f.lat[0], f.lon[0]), f.hdg[0], 8, 20, projection)


def _competition_ma(canvas, f, m, side_alt):
    projection = _competition_map(canvas, m)
    here = {i: projection.project(f.lat[i], f.lon[i]) for i in np.flatnonzero(f.alive)}
    for i, xy in here.items():
        goal = projection.project(*m["goals"][i])
        draw_line(canvas, *xy, *goal, LIGHT_GRAY, 1)
        draw_waypoint(canvas, *goal, m["goal_km"], projection)
    for i, xy in here.items():
        draw_intruder(canvas, *xy, f.hdg[i], projection, 8, 20, m["intrusion_nm"] * NM2KM, f.intrusion[i],
                      color_safe=BLACK)


# name of the task -> (width, height) of the picture, drawing function
PICTURES = {"descent": ((512, 256), _descent), "vertical_cr": ((512, 512), _vertical_cr),
            "plan_waypoint": ((512, 512), _plan_waypoint), "horizontal_cr": ((512, 512), _horizontal_cr),
            "static_obstacle": ((512, 512), _static_obstacle), "sector_cr": ((512, 512), _sector_cr),
            "sector_cr_ma": ((512, 512), _sector_cr_ma), "merge": ((750, 500), _merge),
            "competition_sa": ((512, 512), _competition_sa), "competition_ma": ((512, 512), _competition_ma)}


def size(name):
    """Give ``(width, height)`` of the pictures of a task, in pixels."""
    return PICTURES[name][0]


def shapes(name, frame, map, side_alt=None):
    """Give the shapes of a picture, in the order of drawing.

    name: ``Task.name``. frame: a ``Frame`` of NumPy arrays. map: ``Task.map``. side_alt: altitude [m] of
    the own aircraft in the side view of vertical_cr (the reference uses that of the update before).
    None: the altitude of the frame.
    """
    canvas = Canvas()
    PICTURES[name][1](canvas, frame, map, frame.alt[0] if side_alt is None else side_alt)
    return canvas.shapes
