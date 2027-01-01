"""Record what the reference environments draw (plan step P7).

Run this script with the Python of the reference repo (it has BlueSky). It opens no window:

    cd ~/PycharmProjects/hijax-bluesky
    ~/PycharmProjects/bluesky-gym/.venv/bin/python scripts/record_render.py

Words: a shape is one call of ``pygame.draw`` (line, circle, polygon or rect) with its colour, width, clip
region and pixel positions. A picture is the list of shapes between two updates of the window.

The script flies golden episodes again, with their seed and their recorded actions, in
``render_mode="human"``, and records the four drawing functions. It checks that the flight is that of the
golden file: the same bits of the latitude at the end of each decision. One process per episode.

Output ``tests/golden/render_<env>_<episode>.npz``:

- ``counts`` ``[decisions + 1]``: pictures of ``reset`` (row 0) and of each ``step``.
- ``human_picture`` ``[P]``: index, in the whole episode, of each picture that is kept. Kept: the first, the
  last, the pictures around a change of a colour or of the number of shapes, around an aircraft that
  leaves the picture, and some evenly spaced ones.
- ``human_*`` per shape: ``of`` (index in ``human_picture``), ``kind`` (``KINDS``), ``color``, ``width`` (0: filled),
  ``clip`` (x, y, width, height), ``cut`` (the reference cuts the positions to integers), ``size`` (values of
  the shape), and ``human_values``: the values of all shapes, one after the other (line: x1, y1, x2, y2;
  circle: x, y, radius; polygon: x, y of each corner; rect: x, y, width, height).
- ``images`` ``[2, height, width]`` (index in ``palette``) and ``image_of`` (index in ``human_picture``): two real pictures.
- only the two competition environments: ``rgb_*``, the same values for ``render()`` in ``rgb_array`` mode;
  ``rgb_picture`` is then the number of decisions before the call.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from record_golden import DEFAULT_REF, REPO, save, versions

KINDS = ("line", "circle", "polygon", "rect")
GOLDEN = REPO / "tests" / "golden"
# name of the record -> (environment, golden file with the seed and the actions, arguments, decisions or None)
EPISODES = {
    "descent_seed0_down": ("descent", "gym_descent_seed0_down", {}, None),
    "descent_seed1_land": ("descent", "gym_descent_seed1_land", {}, None),
    "vertical_cr_seed1_land": ("vertical_cr", "gym_vertical_cr_seed1_land", {}, None),
    "vertical_cr_seed1021_down": ("vertical_cr", "gym_vertical_cr_seed1021_down", {}, None),
    "plan_waypoint_seed1_goal": ("plan_waypoint", "gym_plan_waypoint_seed1_goal", {}, None),
    "horizontal_cr_seed1_zero": ("horizontal_cr", "gym_horizontal_cr_seed1_zero", {}, None),
    "sector_cr_seed0_random": ("sector_cr", "gym_sector_cr_seed0_random", {}, None),
    "sector_cr_ma_seed2_zero": ("sector_cr_ma", "gym_sector_cr_ma_seed2_zero", {}, None),
    "static_obstacle_seed1_zero": ("static_obstacle", "gym_static_obstacle_seed1_zero", {}, None),
    "static_obstacle_seed7_zero": ("static_obstacle", "gym_static_obstacle_seed7_zero", {}, None),
    "merge_seed1_runway": ("merge", "gym_merge_seed1_runway", {}, None),
    "competition_sa_seed0_noisy_goal": ("competition_sa", "sa_seed0_noisy_goal", {}, None),
    "competition_ma_seed0_noisy_goal": ("competition_ma", "ma_n10_seed0_noisy_goal", {}, None),
    # the time limit ends the episode for all aircraft
    "competition_ma_seed1_limit": ("competition_ma", "ma_n10_seed1_noisy_goal", {"episode_time_limit": 60.0}, 6),
}
MODULES = {"competition_sa": ("bluesky_gym.envs.competition_env", "CompetitionEnv"),
           "competition_ma": ("bluesky_zoo.competition.competition", "CompetitionZooEnv"),
           "sector_cr_ma": ("bluesky_zoo.sector_cr.sector_cr", "SectorCR"),
           "descent": ("bluesky_gym.envs.descent_env", "DescentEnv"),
           "vertical_cr": ("bluesky_gym.envs.vertical_cr_env", "VerticalCREnv"),
           "plan_waypoint": ("bluesky_gym.envs.plan_waypoint_env", "PlanWaypointEnv"),
           "horizontal_cr": ("bluesky_gym.envs.horizontal_cr_env", "HorizontalCREnv"),
           "sector_cr": ("bluesky_gym.envs.sector_cr_env", "SectorCREnv"),
           "static_obstacle": ("bluesky_gym.envs.static_obstacle_env", "StaticObstacleEnv"),
           "merge": ("bluesky_gym.envs.merge_env", "MergeEnv")}


class Recorder:
    """Keeps the shapes of each picture, through a patch of ``pygame.draw`` and of the window."""

    def __init__(self, pygame):
        self.pygame, self.shapes, self.pictures, self.pixels = pygame, [], [], []
        for name in KINDS:
            setattr(pygame.draw, name, self._patched(name, getattr(pygame.draw, name)))
        update = pygame.display.update

        def shown(*args):
            self.pictures.append(self.take())
            picture = pygame.surfarray.array3d(pygame.display.get_surface()).transpose(1, 0, 2).astype(np.uint32)
            self.pixels.append((picture[..., 0] << 16 | picture[..., 1] << 8 | picture[..., 2]))
            return update(*args)
        pygame.display.update = shown

        class Clock:                                   # no waiting: the flight is not shown to a person
            def tick(self, *args):
                return 0
        pygame.time.Clock = Clock

    def take(self):
        out, self.shapes = self.shapes, []
        return out

    def _patched(self, name, draw):
        def call(surface, color, *args, **kwargs):
            if name == "line":
                flat, width = [*args[0], *args[1]], kwargs.get("width", 1)
            elif name == "circle":
                flat, width = [*args[0], kwargs["radius"]], kwargs.get("width", 0)
            elif name == "polygon":
                flat, width = [v for p in args[0] for v in p], kwargs.get("width", 0)
            else:
                flat, width = [*args[0]], kwargs.get("width", 0)
            if len(args) > (2 if name == "line" else 1) or set(kwargs) - {"width", "radius"}:
                raise RuntimeError(f"unknown arguments of pygame.draw.{name}: {args}, {kwargs}")
            cut = all(isinstance(v, (int, np.integer)) for v in flat)
            self.shapes.append((KINDS.index(name), tuple(self.pygame.Color(color))[:3], width,
                                tuple(surface.get_clip()), cut, [float(v) for v in flat]))
            return draw(surface, color, *args, **kwargs)
        return call


def look(picture):
    """Give what a change of an event changes: the kind, colour and width of each shape."""
    return [s[:3] for s in picture]


def outside(picture, size):
    """Tell which aircraft bodies (lines of width 4 or 5) start outside the picture."""
    w, h = size
    return [not (0 <= s[5][0] < w and 0 <= s[5][1] < h) for s in picture if s[0] == 0 and s[2] in (4, 5)]


def choose(pictures, size, spaced=8, first=14, last=6):
    """Give the sorted indexes of the pictures to keep."""
    n = len(pictures)
    keep = {0, 1, n - 2, n - 1} | set(np.linspace(0, n - 1, spaced).astype(int).tolist())
    change = [k for k in range(1, n) if look(pictures[k]) != look(pictures[k - 1])]
    leave = [k for k in range(1, n) if k not in change and outside(pictures[k], size) != outside(pictures[k - 1], size)]
    for k in change[:first] + change[-last:] + leave[:3]:
        keep |= {k - 1, k}
    return sorted(k for k in keep if 0 <= k < n), change, leave


def border(picture):
    """Give the number of circles and lines that cross the border between the two views of vertical_cr."""
    count = 0
    for kind, _, _, clip, _, v in picture:
        y = clip[1] + clip[3] if clip[1] == 0 else clip[1]
        low, high = (v[1] - v[2], v[1] + v[2]) if kind == 1 else (min(v[1::2]), max(v[1::2]))
        count += clip[3] == 256 and kind in (0, 1) and low < y < high
    return count


def packed(prefix, pictures, index):
    shapes = [(i, *s) for i, k in enumerate(index) for s in pictures[k]]
    return {f"{prefix}_picture": np.array(index, np.int32),
            f"{prefix}_of": np.array([s[0] for s in shapes], np.int16),
            f"{prefix}_kind": np.array([s[1] for s in shapes], np.int8),
            f"{prefix}_color": np.array([s[2] for s in shapes], np.uint8).reshape(-1, 3),
            f"{prefix}_width": np.array([s[3] for s in shapes], np.int16),
            f"{prefix}_clip": np.array([s[4] for s in shapes], np.int16).reshape(-1, 4),
            f"{prefix}_cut": np.array([s[5] for s in shapes], bool),
            f"{prefix}_size": np.array([len(s[6]) for s in shapes], np.int16),
            f"{prefix}_values": np.array([v for s in shapes for v in s[6]], float)}


def fly(bs, cls, mode, golden, arguments, decisions, each):
    """Fly the golden episode. ``each(env)`` runs after the reset and after each decision."""
    meta = json.loads(str(golden["meta"]))
    seed, actions = meta["seed"], golden["actions"][:decisions]
    bs.traf.reset()
    np.random.seed(seed)
    random.seed(seed)
    env = cls(render_mode=mode, **arguments)
    env.reset(seed=seed)
    each(env)
    ends = golden["decision_end_update"] if "decision_end_update" in golden else golden["decision_end_second"]
    for k, action in enumerate(actions):
        if hasattr(env, "possible_agents"):
            env.step({a: action[i].copy() for i, a in enumerate(env.possible_agents) if a in env.agents})
            rows = [i for i, a in enumerate(env.possible_agents) if a in env.agents]
        else:
            env.step(action.copy())
            rows = list(range(golden["lat"].shape[1]))
        if bs.traf.ntraf and len(rows) == bs.traf.ntraf:       # some environments remove all aircraft at the end
            if not np.array_equal(bs.traf.lat, golden["lat"][ends[k]][rows]):
                raise RuntimeError(f"decision {k}: the flight is not that of the golden file")
        each(env)
    return env


def record(name, out, ref):
    env_name, golden_name, arguments, decisions = EPISODES[name]
    sys.path.insert(0, str(ref))
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    warnings.filterwarnings("ignore")
    import importlib

    import bluesky as bs
    import pygame
    module, cls = MODULES[env_name]
    cls = getattr(importlib.import_module(module), cls)
    golden = np.load(GOLDEN / f"{golden_name}.npz")
    cls(render_mode=None, **arguments)                         # starts BlueSky
    rec = Recorder(pygame)
    counts = []
    fly(bs, cls, "human", golden, arguments, decisions, lambda env: counts.append(len(rec.pictures)))
    size = pygame.display.get_surface().get_size()
    keep, change, leave = choose(rec.pictures, size)
    special = max(keep, key=lambda k: border(rec.pictures[k])) if env_name == "vertical_cr" else (change or keep)[0]
    images = [special, keep[-1] if special != keep[-1] else keep[len(keep) // 2]]
    palette, index = np.unique(np.stack([rec.pixels[k] for k in images]), return_inverse=True)
    arrays = {"counts": np.diff([0, *counts]).astype(np.int16), **packed("human", rec.pictures, keep),
              "images": index.reshape(2, *rec.pixels[0].shape).astype(np.uint8),
              "palette": np.stack([palette >> 16, palette >> 8 & 255, palette & 255], axis=1).astype(np.uint8),
              "image_of": np.array([keep.index(k) for k in images], np.int16)}
    if env_name.startswith("competition"):
        pictures = []

        def render(env):
            rec.take()
            picture = env.render()
            assert picture.shape == (size[1], size[0], 3) and picture.dtype == np.uint8
            pictures.append(rec.take())
        fly(bs, cls, "rgb_array", golden, arguments, decisions, render)
        arrays.update(packed("rgb", pictures, choose(pictures, size, 4, 5, 3)[0]))
    meta = {"kind": "render", "env": env_name, "golden": golden_name, "arguments": arguments,
            "decisions": len(counts) - 1, "size": size, "pictures": len(rec.pictures),
            "changes": len(change), "leaves": len(leave), "border": border(rec.pictures[special]),
            "versions": {**versions(ref), "pygame": pygame.version.ver}}
    path = out / f"render_{name}.npz"
    save(path, meta, arrays)
    print(f"{name}: {len(counts) - 1} decisions, {len(rec.pictures)} pictures, kept {len(keep)}, pictures per call "
          f"{sorted(set(arrays['counts'].tolist()))}, changes {len(change)}, leaves {len(leave)}, "
          f"shapes {sorted({len(rec.pictures[k]) for k in keep})}, border {meta['border']}, {path.stat().st_size} bytes",
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref", type=Path, default=DEFAULT_REF)
    p.add_argument("--out", type=Path, default=GOLDEN)
    p.add_argument("--episodes", nargs="*", choices=EPISODES, default=list(EPISODES))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--one", choices=EPISODES, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.one:
        return record(args.one, args.out, args.ref)

    def run(name):
        return subprocess.run([sys.executable, __file__, "--one", name, "--ref", str(args.ref), "--out", str(args.out)],
                              capture_output=True, text=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for name, done in zip(args.episodes, pool.map(run, args.episodes)):
            lines = [line for line in done.stdout.splitlines() if line.startswith(name)]
            print("\n".join(lines) if done.returncode == 0 else f"{name} FAILED\n{done.stderr[-2000:]}")


if __name__ == "__main__":
    main()
