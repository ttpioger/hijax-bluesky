"""Pictures, flight files and videos (plan step P7).

``scripts/record_render.py`` recorded what the reference environments draw: ``tests/golden/render_*.npz``. Here
the port flies the same episodes, through its public classes, and gives the same shapes.

Words: a shape is one line, circle, polygon or rect with its colour, width and pixel positions. A decision is
one ``env.step``. An update is one simulator step.
"""

import functools
import json
import math
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

pytest.importorskip("shapely")
Image = pytest.importorskip("PIL.Image")
pygame = pytest.importorskip("pygame")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

from backend import at_least  # noqa: E402
from toy_task import ToyTask  # noqa: E402

import hijax_bluesky.gym as bluesky_gym  # noqa: E402
from hijax_bluesky.extras.gymnasium_env import TaskEnv  # noqa: E402
from hijax_bluesky.gym import envs  # noqa: E402
from hijax_bluesky.render import FlightFile, FlightFileError, Recorder, draw, fly, flight, save_flights, save_video, scene, video, window  # noqa: E402,E501
from hijax_bluesky.tasks.base import compiled_pictures  # noqa: E402
from hijax_bluesky.tasks.merge import MergeTask  # noqa: E402
from hijax_bluesky.zoo import competition_v0, sector_cr_v0  # noqa: E402

bluesky_gym.register_envs()

GOLDEN = Path(__file__).parent / "golden"
RECORDS = tuple(sorted(p.stem.removeprefix("render_") for p in GOLDEN.glob("render_*.npz")))
CLASSES = {"descent": envs.DescentEnv, "vertical_cr": envs.VerticalCREnv, "plan_waypoint": envs.PlanWaypointEnv,
           "horizontal_cr": envs.HorizontalCREnv, "static_obstacle": envs.StaticObstacleEnv,
           "sector_cr": envs.SectorCREnv, "merge": envs.MergeEnv, "competition_sa": envs.CompetitionEnv,
           "sector_cr_ma": sector_cr_v0.SectorCR, "competition_ma": competition_v0.CompetitionZooEnv}
KINDS = ("line", "circle", "polygon", "rect")

# Limits, approved by the user on 2027-01-01 (D72 in docs/DECISIONS.md). Laptop CPU, the 14 records.
POSITION_LIMIT = 3e-10       # pixel. Measured: 2.1e-11 (rule R2: 10 times, rounded up)
TRACE_LIMIT = 5e-13          # deg, m/s or m, last update of ``trace`` against ``step``
# percent of the pixels that differ from a real picture of BlueSky Gym: two times the measured value, rounded up
PIXEL_LIMIT = {"descent": 0.01, "vertical_cr": 0.1, "plan_waypoint": 0.08, "horizontal_cr": 0.12, "static_obstacle": 0.4,
               "sector_cr": 0.8, "sector_cr_ma": 0.6, "merge": 0.08, "competition_sa": 0.6, "competition_ma": 0.6}


@pytest.fixture(autouse=True)
def no_screen(monkeypatch):
    """SDL draws in memory, and the window does not wait."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(scene, "PICTURES_PER_SECOND", 0)
    yield
    pygame.display.quit()


@functools.lru_cache(None)
def record(name):
    d = dict(np.load(GOLDEN / f"render_{name}.npz"))
    meta = json.loads(str(d["meta"]))
    golden = np.load(GOLDEN / f"{meta['golden']}.npz")
    return d, meta, json.loads(str(golden["meta"]))["seed"], golden["actions"][:meta["decisions"]]


def first_record(env):
    return next(name for name in RECORDS if record(name)[1]["env"] == env)


def loop(env, seed, actions, each=lambda env: None):
    """Fly. Give all returned values as one list of plain values."""
    out = [env.reset(seed=seed)]
    each(env)
    for a in actions:
        if hasattr(env, "possible_agents"):
            if not env.agents:
                break
            out.append(env.step({n: a[i] for i, n in enumerate(env.possible_agents) if n in env.agents}))
        else:
            out.append(env.step(a))
        each(env)
        if not hasattr(env, "possible_agents") and (out[-1][2] or out[-1][3]):
            break
    return out


@functools.lru_cache(None)
def flown(name):
    """Give the ``Flight`` of a record, flown by the port."""
    _, meta, seed, actions = record(name)
    env = Recorder(CLASSES[meta["env"]](**meta["arguments"]))
    loop(env, seed, actions)
    (out,) = env.flights
    return out


def recorded_shapes(d, i, size, prefix="human"):
    """Give picture ``i`` of a record as ``Shape``s, and the flags ``cut``."""
    ends = np.cumsum(d[f"{prefix}_size"])
    rows = np.flatnonzero(d[f"{prefix}_of"] == i)
    shapes = []
    for r in rows:
        clip = tuple(d[f"{prefix}_clip"][r].tolist())
        values = d[f"{prefix}_values"][ends[r] - d[f"{prefix}_size"][r]:ends[r]]
        shapes.append(scene.Shape(KINDS[d[f"{prefix}_kind"][r]], tuple(d[f"{prefix}_color"][r].tolist()),
                                  int(d[f"{prefix}_width"][r]), tuple(values.tolist()),
                                  None if clip == (0, 0, *size) else clip))
    return shapes, d[f"{prefix}_cut"][rows]


def compare(got, want, cut, exact):
    """Check two pictures. Give the largest position difference. exact: shapes with the values before the cut."""
    assert [(s.kind, s.color, s.width, s.clip, len(s.values)) for s in got] == \
           [(s.kind, s.color, s.width, s.clip, len(s.values)) for s in want]
    worst = 0.0
    for g, w, c, e in zip(got, want, cut, exact):
        off = np.abs(np.subtract(g.values, w.values))
        if c:                     # cut to integers: 1 pixel only where the value before the cut is at an integer
            at_edge = np.abs(np.subtract(e.values, np.rint(e.values))) <= at_least(POSITION_LIMIT)
            assert np.all((off == 0) | ((off == 1) & at_edge)), (g, w)
        else:
            worst = max(worst, float(off.max()))
    return worst


def uncut(monkeypatch, name, frame, map, side_alt):
    """Give the shapes with the positions before the cut to integers."""
    with monkeypatch.context() as m:
        m.setattr(scene, "int", lambda v: v, raising=False)
        return scene.shapes(name, frame, map, side_alt)


# --------------------------------------------------------------------------
# the same pictures as BlueSky Gym
# --------------------------------------------------------------------------
def test_the_records_hold_each_environment_and_each_event():
    metas = {name: record(name)[1] for name in RECORDS}
    assert {m["env"] for m in metas.values()} == set(CLASSES) and len(metas) == 14
    flights = {name: flown(name) for name in RECORDS}
    kinds = {name: {e[1] for e in f.events()} for name, f in flights.items()}
    for name in ("vertical_cr_seed1_land", "horizontal_cr_seed1_zero", "sector_cr_seed0_random", "merge_seed1_runway",
                 "sector_cr_ma_seed2_zero", "competition_sa_seed0_noisy_goal", "competition_ma_seed0_noisy_goal"):
        assert {"intrusion", "intrusion_end"} <= kinds[name]
    assert "reached" in kinds["plan_waypoint_seed1_goal"] and "reached" in kinds["static_obstacle_seed7_zero"]
    assert "left" in kinds["competition_ma_seed0_noisy_goal"]
    for name in ("static_obstacle_seed1_zero", "competition_sa_seed0_noisy_goal", "competition_ma_seed0_noisy_goal"):
        f = flights[name]
        assert f.updates[-1] < f.action_frequency and f.result == "not ended" or f.terminated[-1].any()   # inside a decision
    assert flights["static_obstacle_seed1_zero"].info["crashed"][-1, 0] == 1
    assert sum(m["leaves"] > 0 for m in metas.values()) >= 4                    # an aircraft leaves the picture
    assert metas["vertical_cr_seed1021_down"]["border"] >= 1                    # a shape crosses the two views


@pytest.mark.parametrize("name", RECORDS)
def test_shapes_are_those_of_bluesky_gym(name, monkeypatch):
    d, meta, _, _ = record(name)
    f = flown(name)
    assert f.task == meta["env"] and tuple(scene.size(f.task)) == tuple(meta["size"])
    assert np.array_equal(d["counts"], [1, *f.updates]) and len(f) == meta["pictures"]
    worst = 0.0
    for i, k in enumerate(d["human_picture"].tolist()):
        want, cut = recorded_shapes(d, i, meta["size"])
        exact = uncut(monkeypatch, f.task, f.frame(k), f.map, f.frames.alt[max(k - 1, 0)][0])
        worst = max(worst, compare(f.shapes(k), want, cut, exact))
    print(f"{name}: {len(d['human_picture'])} pictures, largest position difference {worst:.1e} pixel")
    assert worst <= at_least(POSITION_LIMIT)


@pytest.mark.parametrize("name", RECORDS)
def test_pixels_are_near_those_of_bluesky_gym(name):
    d, meta, _, _ = record(name)
    f = flown(name)
    for image, k in zip(d["images"], d["human_picture"][d["image_of"]].tolist()):
        want = d["palette"][image]
        got = np.array(f.image(k))
        assert got.shape == want.shape and got.dtype == np.uint8
        share = 100 * np.mean(np.any(got != want, axis=-1))
        print(f"{name}, picture {k}: {share:.3f} % of the pixels differ")
        assert share <= PIXEL_LIMIT[f.task]


@pytest.mark.parametrize("name", [n for n in RECORDS if n.startswith("competition")])
def test_render_gives_the_picture_of_bluesky_gym(name, monkeypatch):
    """``render()`` in mode "rgb_array", after the reset, after decisions and after the end."""
    d, meta, seed, actions = record(name)
    env = CLASSES[meta["env"]](render_mode="rgb_array", **meta["arguments"])
    wanted, seen, count = d["rgb_picture"].tolist(), [], [-1]

    def each(env):
        count[0] += 1
        if count[0] in wanted:
            frame, map = env.camera._frame(env.state), env.camera.map
            want, cut = recorded_shapes(d, wanted.index(count[0]), meta["size"], "rgb")
            got = scene.shapes(env.task.name, frame, map)
            seen.append(compare(got, want, cut, uncut(monkeypatch, env.task.name, frame, map, None)))
            assert np.array_equal(env.render(), np.array(draw.draw(meta["size"], got)))
    loop(env, seed, actions, each)
    assert len(seen) == len(wanted) and max(seen) <= at_least(POSITION_LIMIT)
    if meta["env"] == "competition_ma":                       # no aircraft flies any more: none is drawn
        assert len(scene.shapes(env.task.name, env.camera._frame(env.state), env.camera.map)) == 6


# --------------------------------------------------------------------------
# pictures never change a flight
# --------------------------------------------------------------------------
def same(a, b):
    """Tell if two results have the same types, keys and bits."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return type(a) is type(b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.mark.parametrize("env_name", CLASSES)
def test_a_flight_has_the_same_bits_with_each_render_mode(env_name, monkeypatch):
    _, meta, seed, actions = record(first_record(env_name))
    actions = actions[-12:] if env_name == "static_obstacle" else actions[:12]
    make = functools.partial(CLASSES[env_name], **meta["arguments"])
    base = loop(make(), seed, actions)
    assert len(base) > 2
    picture = []
    rgb = make(render_mode="rgb_array")
    assert same(base, loop(rgb, seed, actions, lambda env: picture.append(env.render())))
    width, height = scene.size(rgb.task.name)
    assert all(p.shape == (height, width, 3) and p.dtype == np.uint8 for p in picture)
    shown, pictures = [], []
    show = window.Window.show
    monkeypatch.setattr(window.Window, "show", lambda self, p: (pictures.append(p), show(self, p)))
    human = make(render_mode="human")
    assert same(base, loop(human, seed, actions, lambda env: (shown.append(env.camera.window.shown), env.render())))
    human.close()
    rec = Recorder(make())
    assert same(base, loop(rec, seed, actions))
    (f,) = rec.flights
    assert np.array_equal(np.diff([0, *shown]), [1, *f.updates])                # pictures of each call
    assert all(np.array_equal(p, np.array(f.image(k))) for k, p in enumerate(pictures)) and len(pictures) == len(f)
    last, now = f.frame(len(f) - 1), rgb.camera._frame(rgb.state)               # the last picture: the state of ``step``
    for a, b in zip(last[:5], now[:5]):
        assert a.tobytes() == b[:len(a)].tobytes()                              # the rows after them are padding


@pytest.mark.parametrize("env_name", CLASSES)
def test_the_trace_ends_at_the_state_of_step(env_name):
    """``trace`` is a second piece of code for the same flight. This test is the guard against a change of one of them."""
    name = RECORDS[[record(n)[1]["env"] for n in RECORDS].index(env_name)]
    _, meta, seed, actions = record(name)
    env = CLASSES[env_name](**meta["arguments"])
    frame, trace, _ = compiled_pictures(env.task)
    decisions = other = 0
    worst = 0.0
    with jax.enable_x64(True):
        env.reset(seed=seed)
        for a in actions:
            row = np.zeros((env.task.n_slots, *env.task.action_spec[2]))
            row[:len(env.task.agents)] = a
            before = env.state
            env.state, out, _ = env._step_fn(before, env._arrays, row)
            frames, flew = (jax.tree.map(np.asarray, v) for v in trace(before, env._arrays, row))
            last, n = jax.tree.map(np.asarray, frame(env.state, env._arrays)), int(flew.sum())
            assert np.array_equal(flew, np.arange(len(flew)) < n) and n > 0
            if env_name.startswith("competition"):
                assert n * env.task.dt == float(env.state.time) - float(before.time)
                assert np.array_equal(frames.alive[n - 1], last.alive) or bool(out.truncated.any()) or env_name[-2:] == "sa"
            elif env_name == "static_obstacle":
                assert n == int(env.state.drift_n) - int(before.drift_n)
                assert np.array_equal(frames.reached[n - 1], last.reached)
            else:
                assert n == len(flew) == env.task.action_frequency
            drawn = last.alive if env_name != "competition_ma" else slice(None)
            assert np.array_equal(frames.intrusion[n - 1][drawn], last.intrusion[drawn])
            off = max(float(np.abs(frames[i][n - 1] - last[i]).max()) for i in range(5))
            decisions, other, worst = decisions + 1, other + (off > 0), max(worst, off)
            if bool(out.done):
                break
    print(f"{env_name}: {other} of {decisions} decisions do not have the same bits, largest difference {worst:.1e}")
    assert worst <= at_least(TRACE_LIMIT)


# --------------------------------------------------------------------------
# flight file
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    path = tmp_path_factory.mktemp("flights") / "all.zip"
    save_flights(path, [flown(name) for name in RECORDS])
    return path


def test_the_index_lists_the_flights(saved):
    file = FlightFile(saved)
    assert len(file) == len(RECORDS) and file.index["format_version"] == 1
    for name, row in zip(RECORDS, file.index["flights"]):
        f, meta = flown(name), record(name)[1]
        assert (row["task"], row["decisions"], row["time"]) == (meta["env"], meta["decisions"], f.updates.sum() * f.dt)
        assert row["total_reward"] == np.nansum(f.reward, axis=0).tolist() and row["seed"] == record(name)[2]
        assert row["baseline"] is None and row["events"] == f.events()
    text = zipfile.ZipFile(saved).read("index.json")
    json.loads(text, parse_constant=lambda c: pytest.fail(f"{c} is not JSON, a browser cannot read it"))


@pytest.mark.parametrize("name", RECORDS)
def test_a_saved_flight_gives_the_same_pictures(name, saved):
    f, g = flown(name), FlightFile(saved)[RECORDS.index(name)]
    assert (len(g), g.task, g.agents, g.result, g.edits) == (len(f), f.task, f.agents, f.result, [])
    assert g.frames.alive[0].all()                              # only real aircraft, no padding
    for key in ("actions", "updates", "reward", "terminated", "truncated"):
        assert np.array_equal(getattr(f, key), getattr(g, key), equal_nan=key == "reward"), key
    assert all(same(f.scenario[k], g.scenario[k]) and f.scenario[k].dtype == g.scenario[k].dtype for k in f.scenario)
    assert all(np.array_equal(f.info[k], g.info[k], equal_nan=f.info[k].dtype.kind == "f") for k in f.info)
    assert flight.STEPS == {"lat": 1e6, "lon": 1e6, "hdg": 100, "tas": 100, "alt": 10, "alive": 1, "intrusion": 1,
                            "reached": 1}                       # part of the format: a change needs a new version
    for key, step in flight.STEPS.items():
        a, b = getattr(f.frames, key), getattr(g.frames, key)
        assert np.abs(a.astype(float) - b.astype(float)).max(initial=0) <= 0.5001 / step
    for k in np.linspace(0, len(f) - 1, 12).astype(int):
        for a, b in zip(f.shapes(k), g.shapes(k), strict=True):
            assert a[:3] == b[:3] and np.abs(np.subtract(a.values, b.values)).max() <= 1


@pytest.mark.parametrize("env_name", CLASSES)
def test_a_saved_flight_flies_again_with_the_same_bits(env_name, tmp_path):
    _, meta, seed, actions = record(first_record(env_name))
    env = Recorder(CLASSES[env_name](**meta["arguments"]))
    base = loop(env, seed, actions[:25])
    env.save(tmp_path / "f.zip")
    f = FlightFile(tmp_path / "f.zip")[0]
    assert same(base, loop(fly.flight_env(f), None, f.actions if len(f.agents) > 1 else f.actions[:, 0]))
    again = fly.fly_again(f)
    assert flight._dump(again.to_json()) == flight._dump(env.flights[0].to_json())
    assert flight._dump(again.summary()) == flight._dump(env.flights[0].summary())


def test_precision(tmp_path):
    """In a program that did not set ``jax_enable_x64``: the public classes fly and draw in float64, and a flight of an
    ``extras`` class in float32 flies again in float32."""
    _, _, seed, actions = record("merge_seed1_runway")
    want, got = [], []
    for x64, pictures in ((True, want), (False, got)):
        with jax.enable_x64(x64):
            env = Recorder(envs.MergeEnv(render_mode="rgb_array"))
            loop(env, seed, actions[:5], lambda env: pictures.append(env.render()))
            pictures.append(flight._dump(env.flights[0].to_json()))
            assert env.flights[0].precision == "float64"
    assert all(np.array_equal(a, b) for a, b in zip(want, got, strict=True))
    with jax.enable_x64(False):
        env = Recorder(TaskEnv(MergeTask()))
        base = loop(env, seed, actions[:5])
        env.save(tmp_path / "f.zip")
    f = FlightFile(tmp_path / "f.zip")[0]
    assert f.precision == "float32" and flight._dump(f.to_json()) != want[-1]
    assert same(base, loop(fly.flight_env(f), None, f.actions[:, 0]))
    assert flight._dump(fly.fly_again(f).to_json()) == flight._dump(env.flights[0].to_json())


def test_a_user_task_can_be_drawn_but_not_flown_again(tmp_path):
    class MyMerge(MergeTask):
        pass
    env = Recorder(TaskEnv(MyMerge()))
    loop(env, 0, np.zeros((2, 2)))
    env.save(tmp_path / "f.zip")
    f = FlightFile(tmp_path / "f.zip")[0]
    assert f.arguments is None and f.image(0).size == (750, 500)
    with pytest.raises(ValueError, match="task class of a user"):
        fly.fly_again(f)


def test_the_recorder_keeps_seed_episode_and_result(tmp_path):
    env = Recorder(gym.make("StaticObstacleEnv-v0", max_episode_steps=3))
    with pytest.raises(ValueError, match="no flight"):
        env.save(tmp_path / "f.zip")
    for seed in (7, None, 5, None):
        env.reset(seed=seed)
        for _ in range(3):
            if any(env.step(np.zeros(2))[2:4]):
                break
    got = [(f.seed, f.episode, f.result, len(f.actions)) for f in env.flights]
    assert got[0] == (7, 0, "truncated", 3) and got[1][:2] == (7, 1) and got[2] == (5, 0, "terminated", 1)
    assert got[3][:2] == (5, 1)
    assert env.flights[2].info["crashed"][-1, 0] == 1
    env.reset()                                                    # an episode with no decision is not a flight
    assert len(env.flights) == 4
    with pytest.raises(ValueError, match="already"):
        Recorder(env)
    flights = env.flights
    flights[1].baseline = 0
    save_flights(tmp_path / "f.zip", flights)
    assert FlightFile(tmp_path / "f.zip")[1].baseline == 0
    flights[1].baseline = 9
    with pytest.raises(ValueError, match="baseline"):
        save_flights(tmp_path / "g.zip", flights)
    assert [p.name for p in tmp_path.iterdir()] == ["f.zip"]       # no half file stays


def test_a_recorder_needs_a_single_environment_with_a_picture():
    with pytest.raises(TypeError, match="make_vec"):
        Recorder(gym.make_vec("MergeEnv-v0", num_envs=2, n_scenarios=2))
    with pytest.raises(TypeError, match="another package"):
        Recorder(gym.make("CartPole-v1"))
    with pytest.raises(ValueError, match="no picture"):
        Recorder(TaskEnv(ToyTask()))


def test_a_scenario_object_gives_its_own_map(tmp_path):
    """The centre of a given scenario is not that of the task (the picture needs it)."""
    from hijax_bluesky.scenario_gen import make_generator
    one = make_generator("competition", n_obstacles=5, n_intruders=10, center=(40.0, -3.0)).generate(np.random.default_rng(4))
    env = Recorder(envs.CompetitionEnv(scenario=one))
    loop(env, 1, np.zeros((3, 2)))
    f = env.flights[0]
    assert f.map["center"].tolist() == [40.0, -3.0]
    x, y = f.shapes(0)[-1].values[:2]
    assert 0 < x < 512 and 0 < y < 512
    again = fly.fly_again(f)
    assert again.map["center"].tolist() == [40.0, -3.0]
    batch = gym.make_vec("CompetitionEnv-v0", num_envs=2, scenario=one, render_mode="rgb_array")
    batch.reset(seed=0)
    assert np.array_equal(batch.render()[1], np.array(f.image(0)))


def rewrite(source, out, change):
    """Copy a flight file. change: ``{name: new content or None}``."""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as new:
        names = [*old.namelist(), *(n for n in change if n not in old.namelist())]
        for name in names:
            data = change[name] if name in change else old.read(name)
            if data is not None:
                new.writestr(name, data)
    return out


def test_a_wrong_file_is_a_clear_error(saved, tmp_path):
    entry, out = flight.ENTRY.format(0), tmp_path / "bad.zip"
    index = json.loads(zipfile.ZipFile(saved).read("index.json"))
    data = json.loads(zipfile.ZipFile(saved).read(entry))

    def check(change, match, **kwargs):
        with pytest.raises(FlightFileError, match=match):
            FlightFile(rewrite(saved, out, change), **kwargs)[0]
    for name in ("../x.json", "/etc/x.json", "flights/../../000001.json", "flights/1.json", "code.pkl"):
        check({name: b"{}"}, "unknown entry")
    check({"index.json": None}, "no index.json")
    check({entry: None}, "do not agree")
    check({"index.json": json.dumps({**index, "format_version": 99})}, "version 99")
    check({"index.json": json.dumps({**index, "format": "x"})}, "format")
    check({"index.json": b"[1, 2"}, "damaged")
    check({entry: b"\x00\xff"}, "damaged")
    check({entry: b"[" * 100_000}, "damaged")
    check({entry: b"{}"}, "damaged")
    check({entry: json.dumps({**data, "updates": data["updates"][:-1]})}, "moments")
    check({entry: json.dumps({**data, "actions": data["actions"][:-1]})}, "actions does not fit")
    check({entry: json.dumps({**data, "reward": "x"})}, "reward")
    key = next(iter(data["scenario"]))
    check({entry: json.dumps({**data, "scenario": {key: {"dtype": "O", "shape": [1], "values": [1]}}})}, "unknown type")
    check({entry: json.dumps({**data, "scenario": {key: {"dtype": "<f8", "shape": [9], "values": [1]}}})}, "shape")
    for key, values in {"dt": (math.nan, math.inf, "nan", -1, 0, True), "action_frequency": (-5, 0, 2.5, math.nan)}.items():
        for value in values:
            check({entry: json.dumps({**data, key: value})}, f"{key} is|damaged")
    check({entry: json.dumps(data).replace(f'"dt": {data["dt"]}', '"dt": 1e999')}, "dt is inf")
    total = sum(data["updates"])
    check({entry: json.dumps({**data, "updates": [total + 5, -5, *[0] * (len(data["updates"]) - 2)]})}, "negative")
    check({entry: json.dumps({**data, "map": {**data["map"], "center": [math.nan, 1]}})}, "damaged")
    check({entry: json.dumps({**data, "map": {**data["map"], "center": [None, 1]}})}, "not a finite number")
    for value in (-1, len(RECORDS), "0", 0.5, True):
        rows = [{**index["flights"][0], "baseline": value}, *index["flights"][1:]]
        check({"index.json": json.dumps({**index, "flights": rows})}, "baseline")
    wrong = [{**index["flights"][0], "task": "other"}, *index["flights"][1:]]
    check({"index.json": json.dumps({**index, "flights": wrong})}, "unknown task")
    with pytest.raises(FlightFileError, match="larger than 1000000 bytes"):        # before it is unpacked
        FlightFile(rewrite(saved, out, {entry: b" " * 2_000_000}), max_bytes=1_000_000)[0]
    whole = saved.read_bytes()
    for part in (b"", b"text", whole[:len(whole) // 2]):
        out.write_bytes(part)
        with pytest.raises(FlightFileError, match="not a flight file"):
            FlightFile(out)
    half = bytearray(whole)
    start = zipfile.ZipFile(saved).getinfo(entry).header_offset
    half[start + 200:start + 400] = bytes(200)
    out.write_bytes(half)
    with pytest.raises(FlightFileError, match="damaged"):
        FlightFile(out)[0]
    with pytest.raises(IndexError, match="no flight 99"):
        FlightFile(saved)[99]
    other = FlightFile(saved)[0]
    other.arguments = {**other.arguments, "unknown": 1}
    with pytest.raises(ValueError, match="do not fit"):
        fly.make_task(other)


# --------------------------------------------------------------------------
# GIF and MP4
# --------------------------------------------------------------------------
def test_gif_and_mp4_have_the_right_pictures_size_and_speed(saved, tmp_path):
    for env_name in ("merge", "descent"):
        number = RECORDS.index(first_record(env_name))
        f = FlightFile(saved)[number]
        size, n = scene.size(env_name), len(f)
        index = video.times(n, 120, 30)
        assert index[0] == 0 and index[-1] == n - 1 and len(index) == (n - 1) // 4 + 1 + ((n - 1) % 4 > 0)
        assert save_video(saved, tmp_path / "f.mp4", flight=number) == len(index)
        reader = imageio_ffmpeg.read_frames(str(tmp_path / "f.mp4"))
        meta = next(reader)
        pictures = [np.frombuffer(p, np.uint8).reshape(size[1], size[0], 3) for p in reader]
        assert tuple(meta["size"]) == size and meta["fps"] == 30 and len(pictures) == len(index)
        assert np.abs(pictures[-1].astype(int) - np.array(f.image(n - 1))).mean() < 3      # the coding loses a little
        assert np.abs(pictures[0].astype(int) - np.array(f.image(0))).mean() < 3
        count = save_video(f, tmp_path / "f.gif")
        with Image.open(tmp_path / "f.gif") as gif:
            total = 0
            for k in range(gif.n_frames):                          # Pillow joins equal pictures and adds their times
                gif.seek(k)
                total += gif.info["duration"]
            assert gif.size == size and total == 40 * count and gif.n_frames <= count
            assert np.array_equal(np.array(gif.convert("RGB")), np.array(f.image(n - 1)))
        assert abs(total / 1000 - (n - 1) / 120) < 0.09
    assert video.times(241, 120, 120) == list(range(241)) and video.times(1, 120, 30) == [0]
    assert video.times(11, 10, 100) == [k // 10 for k in range(101)]


def test_video_errors(saved, tmp_path):
    for name, match in (("f.avi", "mp4 or .gif"), ("f", "mp4 or .gif")):
        with pytest.raises(ValueError, match=match):
            save_video(saved, tmp_path / name)
    with pytest.raises(ValueError, match="more than 0"):
        save_video(saved, tmp_path / "f.gif", speed=0)
    with pytest.raises(IndexError, match="no flight 99"):
        save_video(saved, tmp_path / "f.gif", flight=99)


NO_JAX = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("jax", "jaxlib", "gymnasium", "pettingzoo", "pygame"):
            raise ImportError(name + " is blocked")
sys.meta_path.insert(0, Block())
from hijax_bluesky.render.__main__ import main
main([sys.argv[1]])
main([sys.argv[1], "--flight", sys.argv[3], "--out", sys.argv[2] + ".gif"])
main([sys.argv[1], "--flight", sys.argv[3], "--out", sys.argv[2] + ".mp4"])
"""


def test_a_flight_file_is_drawn_without_jax_and_without_a_screen(saved, tmp_path):
    environment = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")}
    number = str(RECORDS.index("competition_ma_seed1_limit"))
    done = subprocess.run([sys.executable, "-c", NO_JAX, str(saved), str(tmp_path / "f"), number], env=environment,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = done.stdout.splitlines()
    assert len(lines) == len(RECORDS) + 2 and "competition_ma, seed 1, episode 0" in lines[int(number)]
    assert (tmp_path / "f.gif").stat().st_size > 1000 and (tmp_path / "f.mp4").stat().st_size > 1000


def test_the_command_gives_short_errors(tmp_path):
    (tmp_path / "x.zip").write_bytes(b"text")
    done = subprocess.run([sys.executable, "-m", "hijax_bluesky.render", str(tmp_path / "x.zip")], capture_output=True,
                          text=True)
    assert done.returncode == 1 and "not a flight file" in done.stderr and "Traceback" not in done.stderr


# --------------------------------------------------------------------------
# packages, modes, checks of the libraries
# --------------------------------------------------------------------------
def test_the_import_loads_no_other_package():
    code = ("import sys, hijax_bluesky.render; "
            "print([m for m in ('jax', 'PIL', 'pygame', 'imageio_ffmpeg', 'gymnasium') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"


def test_a_missing_package_names_its_extra(monkeypatch, saved, tmp_path):
    for module, extra in (("PIL", "render"), ("pygame", "window")):
        with monkeypatch.context() as m:
            m.setitem(sys.modules, module, None)
            with pytest.raises(ImportError, match=rf"hijax-bluesky\[{extra}\]"):
                envs.MergeEnv(render_mode="human")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "imageio_ffmpeg", None)
        with pytest.raises(ImportError, match=r"hijax-bluesky\[video\]"):
            save_video(saved, tmp_path / "f.mp4")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "PIL", None)
        with pytest.raises(ImportError, match=r"hijax-bluesky\[render\]"):
            save_video(saved, tmp_path / "f.gif")
        with pytest.raises(ImportError, match=r"hijax-bluesky\[render\]"):
            save_video(saved, tmp_path / "f.mp4")
        assert not (tmp_path / "f.mp4").exists()                            # ffmpeg did not start
        env = gym.make("MergeEnv-v0", render_mode="rgb_array")              # no error until somebody looks
        env.reset(seed=0)
        env.step(np.zeros(2))
        with pytest.raises(ImportError, match=r"hijax-bluesky\[render\]"):
            env.render()
        rec = Recorder(envs.MergeEnv())                                     # recording needs no package
        loop(rec, 0, np.zeros((2, 2)))
        rec.save(tmp_path / "f.zip")
    assert len(FlightFile(tmp_path / "f.zip")) == 1


def test_stable_baselines3_asks_for_pictures_by_itself(monkeypatch):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_util import make_vec_env
    env = make_vec_env("MergeEnv-v0", n_envs=2, seed=0)
    assert env.render_mode == "rgb_array"
    env.reset()
    assert env.render().shape[-1] == 3
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "PIL", None)
        env = make_vec_env("MergeEnv-v0", n_envs=2, seed=0)
        env.reset()
        env.step(np.zeros((2, 2)))


@pytest.mark.parametrize("env_name", CLASSES)
def test_render_rules(env_name):
    cls = CLASSES[env_name]
    assert set(cls.metadata["render_modes"]) == {"rgb_array", "human"} and cls.metadata["render_fps"] == 120
    env = cls(render_mode="rgb_array")
    with pytest.raises(RuntimeError, match="reset"):
        env.render()
    assert cls().render() is None and env.render_mode == "rgb_array"
    env.close()
    env.close()
    human = cls(render_mode="human")
    human.close()                                                           # before the window opened
    for _ in range(2):                                                      # a second reset, and after close()
        human.reset(seed=1)
        human.reset(seed=2)
        assert pygame.display.get_surface().get_size() == scene.size(env_name)
        human.close()
        human.close()
        assert pygame.display.get_surface() is None


def test_no_screen_is_a_clear_error(monkeypatch):
    pygame.display.quit()
    monkeypatch.setenv("SDL_VIDEODRIVER", "x11")
    monkeypatch.setenv("DISPLAY", ":987")
    env = envs.DescentEnv(render_mode="human")
    with pytest.raises(RuntimeError, match="without a screen"):
        env.reset(seed=0)


def test_rgb_array_list():
    env = gym.make("DescentEnv-v0", render_mode="rgb_array_list")
    env.reset(seed=0)
    env.step(-np.ones(1))
    pictures = env.render()
    assert len(pictures) == 2 and pictures[0].shape == (256, 512, 3) and not np.array_equal(*pictures)


@pytest.mark.parametrize("env_id", bluesky_gym.ENVS)
def test_the_batch_gives_one_picture_per_episode(env_id):
    with pytest.raises(ValueError, match='vectorization_mode="sync"'):
        gym.make_vec(env_id, num_envs=2, n_scenarios=3, render_mode="human")
    batch = gym.make_vec(env_id, num_envs=3, n_scenarios=3, render_mode="rgb_array")
    with pytest.raises(RuntimeError, match="reset"):
        batch.render()
    batch.reset(seed=3)
    ids, zero = batch.unwrapped.scenario_id, np.zeros(batch.single_action_space.shape)
    assert len(set(ids.tolist())) == 3                          # three scenarios, so a wrong map is found
    singles = [gym.make(env_id, render_mode="rgb_array") for _ in ids]
    for env, k in zip(singles, ids):
        env.reset(seed=int(k))
        env.step(zero)
    batch.step(np.stack([zero] * 3))
    pictures = batch.render()
    assert isinstance(pictures, tuple) and len(pictures) == 3
    for picture, env in zip(pictures, singles):
        assert np.array_equal(picture, env.render())
    assert gym.make_vec(env_id, num_envs=2, n_scenarios=2).render() is None


@pytest.mark.parametrize("env_id", bluesky_gym.ENVS)
@pytest.mark.filterwarnings("ignore:.*(infinity|normalized|render|window)")
def test_gymnasium_check_env_with_rendering(env_id):
    check_env(gym.make(env_id, render_mode="rgb_array").unwrapped)


def test_pettingzoo_api_with_a_recorder():
    env = Recorder(sector_cr_v0.SectorCR(n_agents=4, render_mode="rgb_array"))
    parallel_api_test(env, num_cycles=30)
    assert env.flights and env.render().shape == (512, 512, 3)
