"""The scripts of step P8: the proof of training and the speed script. No BlueSky here; ``scripts/check_proof.py`` has those controls.

- The environment server: each way to stop gives a clear error, and the flights are those of the environment without a server.
- A short training in the port: the same twice, and an episode flown again gives its stored checksum.
- The judging code on made-up data: each word of the rules (D76, D77) must be possible.
- The speed script: the result file holds no personal data, and different flights give no factor.
"""

import getpass
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("shapely")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_pair  # noqa: E402
import demo_speed  # noqa: E402
import judge_training as judge  # noqa: E402
import swap_test  # noqa: E402
import train_pair  # noqa: E402
from env_client import EpisodeSum, RemoteEnv, Server, ServerError, read_rows  # noqa: E402

import hijax_bluesky.gym as bluesky_gym  # noqa: E402

bluesky_gym.register_envs()
PY = sys.executable


# ---- the server ----
def test_errors_of_the_server_are_clear():
    with pytest.raises(ServerError, match="no Python program at '/no/python'"):
        Server("port", "DescentEnv-v0", "/no/python")
    with pytest.raises(ServerError, match="NoEnv"):
        Server("port", "NoEnv-v0", PY)


def test_a_server_that_stops_or_hangs_is_an_error():
    with Server("port", "DescentEnv-v0", PY) as server:
        env = RemoteEnv(server)
        env.reset(seed=0)
        server.process.kill()
        with pytest.raises(ServerError, match="stopped. Exit code: -9"):
            env.step(np.zeros(1))
    with Server("port", "DescentEnv-v0", PY) as server:
        env = RemoteEnv(server)
        env.reset(seed=0)
        server.timeout = 1.0
        os.kill(server.process.pid, signal.SIGSTOP)
        with pytest.raises(ServerError, match="no answer in 1 s"):
            env.step(np.zeros(1))
    with Server("port", "DescentEnv-v0", PY) as server:
        with pytest.raises(ServerError, match="Error in the server"):
            RemoteEnv(server).step(np.zeros(1))                # no reset before


@pytest.mark.parametrize("env_id", ["DescentEnv-v0", "MergeEnv-v0"])
def test_the_server_gives_the_flights_of_the_environment(env_id):
    own = gym.make(env_id)
    with Server("port", env_id, PY) as server:
        env = RemoteEnv(server)
        assert env.observation_space == own.observation_space and env.action_space == own.action_space
        assert list(env.observation_space.spaces) == list(own.observation_space.spaces)
        rng = np.random.default_rng(0)
        for seed in (5, None):
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
            a, b = env.reset(seed=seed)[0], own.reset(seed=seed)[0]
            done = False
            while not done:
                assert all(np.array_equal(a[k], b[k]) for k in b)
                action = rng.uniform(-1, 1, own.action_space.shape)
                a, *x, _ = env.step(action)
                b, *y, _ = own.step(action)
                assert x == y
                done = y[1] or y[2]


# ---- a short training ----
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The same short training of descent two times, in the port."""
    pytest.importorskip("stable_baselines3")
    out = tmp_path_factory.mktemp("runs")
    return out, [train_pair.train(train_pair.parse(
        ["--env", "DescentEnv-v0", "--simulator", "port", "--seed", "3", "--steps", "2048", "--out", str(out), "--name", name,
         "--python", PY, "--any-sb3", "--save-every", "1000"])) for name in ("a", "b")]


def test_the_same_training_twice_is_equal(runs):
    out, (a, b) = runs
    assert a["weights_start"] != a["weights_end"] == b["weights_end"]
    assert a["episodes_checksum"] == b["episodes_checksum"]
    assert a["steps_done"] == 2048 and a["episodes_finished"] == len(read_rows(out / "runs/a"))
    assert {p.name for p in (out / "runs/a").glob("*.zip")} == {"step_00001000.zip", "step_00002000.zip", "final.zip"}


def test_an_episode_flown_again_gives_its_checksum(runs):
    out = runs[0]
    row = read_rows(out / "runs/a")[7]
    actions = check_pair.actions_of(out / "runs/a", row, 1)
    with Server("port", "DescentEnv-v0", PY) as server:
        assert check_pair.fly_again(server, "DescentEnv-v0", 3, 7, actions)[0] == row["checksum"]
        actions = actions.copy()
        actions[4] = np.nextafter(actions[4], 2)
        assert check_pair.fly_again(server, "DescentEnv-v0", 3, 7, actions)[0] != row["checksum"]


def test_a_run_is_not_overwritten(runs):
    out = runs[0]
    args = ["--env", "DescentEnv-v0", "--simulator", "port", "--seed", "3", "--steps", "2048", "--out", str(out), "--name"]
    with pytest.raises(SystemExit, match="complete"):
        train_pair.train(train_pair.parse([*args, "a", "--python", PY, "--any-sb3"]))
    (out / "runs/c").mkdir()
    (out / "runs/c/episodes.csv").write_text("broken")
    with pytest.raises(SystemExit, match="--again"):
        train_pair.new_folder(out / "runs/c", False)
    assert train_pair.new_folder(out / "runs/c", True) == 1
    assert (out / "runs/c.broken1/episodes.csv").read_text() == "broken"


def test_another_version_of_the_learner_is_refused(runs, monkeypatch):
    import stable_baselines3
    monkeypatch.setattr(stable_baselines3, "__version__", "2.9.2")
    with pytest.raises(SystemExit, match="2.8.0"):
        train_pair.train(train_pair.parse(["--env", "DescentEnv-v0", "--simulator", "port", "--seed", "3", "--steps", "2048"]))


def test_the_swap_test_gives_the_flights_of_a_user(runs):
    """With a server and two workers, and in one process: equal. The model flies, and without noise."""
    model = str(runs[0] / "runs/a/final.zip")
    policies, seeds = ["none", "random", model], range(40, 70)
    a = swap_test.fly_all("DescentEnv-v0", "port", policies, seeds, workers=2, python=PY)
    b = swap_test.fly_all("DescentEnv-v0", "port", policies, seeds, workers=1, in_process=True)
    assert all(np.array_equal(a[p][f], b[p][f]) for p in policies for f in a[p])
    assert len({a[p]["return"].mean() for p in policies}) == 3
    env, total, done = gym.make("DescentEnv-v0"), 0.0, False
    env.reset(seed=41)
    while not done:
        _, r, te, tr, _ = env.step(np.zeros(1, np.float32))
        total, done = total + r, te or tr
    assert total == a["none"]["return"][1]


# ---- rule 1 ----
def decision(altitude, reward=-1.0, end=False, **info):
    return {"altitude": np.array([altitude])}, reward, end, False, {"total_reward": 0.0, **info}


def test_a_round_off_that_moves_a_float32_value_is_accepted():
    edge = 1.0 + 2.0**-24                                      # half way between two float32 values
    limits = {"obs_altitude": 3e-15, "reward": 2e-11}
    flight = lambda *v: [decision(1.0)] + [decision(x) for x in v]
    look = lambda a, b, n=None: check_pair.explain("DescentEnv-v0", a, b, limits, n)
    found = look(flight(1.5, edge - 1e-15, 1.5), flight(1.5, edge + 1e-15, 1.5))
    assert found["ok"] and found["decision"] == 2 and found["different_decisions"] == 1
    found = look(flight(1.5, edge - 1e-12), flight(1.5, edge + 1e-12))
    assert not found["ok"] and list(found["over_the_limit"]) == ["obs_altitude"]
    found = look(flight(edge - 1e-15, 1.5), flight(edge + 1e-15, 1.6))         # an error after a harmless difference
    assert not found["ok"] and (found["decision"], found["wrong_decision"]) == (1, 2)
    assert look(flight(1.5, 1.5), flight(1.5, 1.6), 1)["ok"]                   # the second action differs: not comparable after it
    assert not look(flight(1.5, 1.5), flight(1.5))["ok"]                       # one flight is longer
    found = look([decision(1.0), decision(2.0)], [decision(1.0), decision(2.0, end=True)])
    assert not found["ok"] and not found["end_flags_and_counters_equal"]
    assert look(flight(1.5), flight(1.5))["decision"] is None


def merge_decision(wpt=100.0, intruder=50.0, reward=-0.1, end=False, faf=0, hits=0):
    obs = {k: np.zeros(5) for k in ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track")}
    obs.update({k: np.zeros(1) for k in ("cos_drift", "sin_drift", "airspeed", "faf_reached")},
               waypoint_distance=np.array([wpt / 250]), intruder_distance=np.array([intruder, 60, 70, 80, 90]) / 250)
    return obs, reward, end, False, {"faf_reach": faf, "total_intrusions": hits, "average_drift": 0.1}


def test_a_flag_may_differ_only_at_its_threshold():
    limits, _ = check_pair.limits_of_the_tests("MergeEnv-v0")
    look = lambda a, b: check_pair.explain("MergeEnv-v0", [merge_decision(), merge_decision(**a)], [merge_decision(), merge_decision(**b)], limits)
    e = 1e-11                                                                  # NM, inside both limits (5e-11 and 1.25e-9)
    cases = [(dict(intruder=4 - e, reward=-1.1, hits=1), dict(intruder=4 + e)),
             (dict(wpt=10 - e, reward=0.9, faf=1), dict(wpt=10 + e)),
             (dict(wpt=20 - e, faf=2, end=True), dict(wpt=20 + e, faf=1))]
    for a, b in cases:
        for one, other in ((a, b), (b, a)):
            found = look(one, other)
            assert found["ok"] and found["at_a_threshold"] == 1, (one, other, found)
    for a, b in ((dict(intruder=3.9, reward=-1.1, hits=1), dict(intruder=3.9)),                   # not at the threshold
                 (dict(intruder=4 - e, reward=-1.1, hits=1), dict(intruder=4 + 1e-6)),            # a large difference
                 (dict(intruder=4 - e, reward=-2.1, hits=2), dict(intruder=4 + e)),               # two counts, one intruder
                 (dict(intruder=4 - e, reward=-0.5, hits=1), dict(intruder=4 + e)),               # a wrong reward
                 (dict(wpt=20 - e, faf=1, reward=0.9), dict(wpt=20 + e)),                         # the wrong threshold
                 (dict(wpt=20 - e, faf=1, end=True), dict(wpt=20 + e, faf=1))):                   # an end with no reason
        assert not look(a, b)["ok"], (a, b)


def test_the_sums_of_an_episode_have_weighted_limits():
    limits, info_limit = check_pair.limits_of_the_tests("MergeEnv-v0")
    row = {"episode": "0", "decisions": "50", "return": "-5.0", "average_drift": "1.0", "total_reward": "-5.0",
           "inverse_distance": repr(50 / 100.0), "checksum": "x"}              # 100 m from the waypoint
    over = lambda **change: check_pair.info_over(row, {**row, **change}, limits, info_limit)[1]
    assert not over(average_drift=repr(1 + 3e-10)) and list(over(average_drift=repr(1 + 5e-10))) == ["average_drift"]
    assert not over(total_reward=repr(-5 - 1e-9)) and list(over(total_reward=repr(-5 - 3e-9))) == ["total_reward"]


class InOrder:
    """A pool without threads."""
    def __init__(self, workers): pass
    def __enter__(self): return self
    def __exit__(self, *error): pass
    def map(self, function, values): return [function(v) for v in values]


def test_compare_two_runs(runs, monkeypatch):
    out = runs[0] / "runs"
    look = lambda b: check_pair.compare(out / "a", b, "DescentEnv-v0", 3, (PY, PY), ("port", "port"))
    found = look(out / "b")
    assert found["words"] == "same" and found["first_difference"] is None and found["actions_differ_from_decision"] is None

    def changed(name, edit):
        shutil.copytree(out / "b", out / name)
        lines = (out / name / "episodes.csv").read_text().splitlines()
        lines[6] = edit(lines[6].split(","), lines[0].split(","))
        (out / name / "episodes.csv").write_text("\n".join(lines) + "\n")
        return look(out / name)

    def info(row, names):
        row[names.index("total_reward")] = repr(float(row[names.index("total_reward")]) + 1e-6)
        return ",".join(row)
    found = changed("info", info)                                              # equal checksums, another number in ``info``
    assert found["words"] == "error in the port" and found["wrong_info"][0]["episode"] == 5

    def checksum(row, names):
        row[names.index("checksum")] = "0" * 32
        return ",".join(row)
    found = changed("sum", checksum)                                           # a difference that the flights do not show
    assert found["words"] == "error in the port" and not found["first_difference"]["flown_again_as_stored"]

    # A harmless difference passes, but only if each flight has its stored checksum.
    edge, stored = 1.0 + 2.0**-24, read_rows(out / "a")[5]["checksum"]
    flights = iter([])
    monkeypatch.setattr(check_pair, "ThreadPoolExecutor", InOrder)
    monkeypatch.setattr(check_pair, "fly_again", lambda server, env_id, seed, k, actions, done: next(flights))
    for second, words in (("0" * 32, "same"), ("1" * 32, "error in the port")):
        pairs = {0: (stored, [decision(1.0), decision(edge - 1e-15)]), 1: (second, [decision(1.0), decision(edge + 1e-15)])}
        flights = iter([pairs[0], pairs[1]])
        found = look(out / "sum")
        assert found["words"] == words and found["first_difference"]["decision"] == 1


def test_merge_differences_have_the_weights_of_the_tests():
    zero = {k: np.zeros(5) for k in ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track", "intruder_distance")}
    a = {**zero, **{k: np.zeros(1) for k in ("cos_drift", "sin_drift", "airspeed", "faf_reached")},
         "waypoint_distance": np.array([0.1]), "vx_r": np.full(5, 0.02)}
    b = {**a, "cos_drift": np.array([1e-12]), "sin_track": np.full(5, 1e-10)}
    found = check_pair.differences("MergeEnv-v0", (a, 1.0), (b, 1.0 + 2.0**-40))
    assert found["obs_drift_times_distance"] == pytest.approx(1e-12 * 46300)   # 0.1 x 250 NM in m
    assert found["obs_track_times_speed"] == pytest.approx(1e-10 * 3)          # 0.02 x 150 m/s
    assert found["reward_times_distance"] == pytest.approx(2.0**-40 * 46300)
    limits, _ = check_pair.limits_of_the_tests("MergeEnv-v0")
    assert set(found) <= set(limits) | {"obs_faf_reached"}                     # a flag: must be equal


def test_the_checksum_sees_each_part():
    obs = {"altitude": np.array([1.0])}
    def check(action=0.5, altitude=2.0, reward=-1.0, end=(False, False), faf=0, hits=1, drift=0.1):
        total = EpisodeSum("MergeEnv-v0", obs)
        total.step(np.array([action]), {"altitude": np.array([altitude]), "waypoint_distance": np.ones(1)}, reward, *end,
                   {"faf_reach": faf, "total_intrusions": hits, "average_drift": drift})
        return total.row()["checksum"]
    parts = [{}, {"action": 0.5 + 1e-16 * 2}, {"altitude": 2.0 + 2.5e-7}, {"reward": -1.0 - 2e-7}, {"end": (True, False)},
             {"end": (False, True)}, {"faf": 1}, {"hits": 2}]
    assert len({check(**p) for p in parts}) == len(parts)
    assert check(altitude=2.0 + 1e-12) == check() == check(drift=0.2)          # below float32; not a counter


# ---- rules 2 to 5 ----
def test_rule_2():
    assert judge.rule_2([-20, -21, -19, -20, -22], [-65, -103])["words"] == "learned"
    assert judge.rule_2([-20, -90, -19, -95, -22], [-65, -103])["words"] == "not learned"      # a wide interval
    assert judge.rule_2([-70, -71, -69, -70, -72], [-65, -103])["words"] == "not learned"


def test_rule_3_gives_each_word():
    bluesky, gap = np.array([-20.0, -22, -21, -19, -23]), 40.0
    small = np.array([0.3, -0.2, 0.1, -0.4, 0.2])
    assert judge.rule_3(bluesky, bluesky, gap)["words"] == "same"
    assert judge.rule_3(bluesky, bluesky + small, gap)["words"] == "same"
    for sign in (-1, 1):
        assert judge.rule_3(bluesky, bluesky + sign * 0.2 * gap + small, gap)["words"] == "not the same"
    wide = np.array([12.0, -14, 9, -10, 3])
    assert judge.rule_3(bluesky, bluesky + wide, gap)["words"].startswith("not decided: extend")
    assert judge.rule_3(np.tile(bluesky, 2), np.tile(bluesky + wide, 2), gap)["words"] == "not decided"
    assert judge.rule_3(bluesky, bluesky, -1.0)["words"].startswith("not used")


def test_the_interval_is_that_of_student():
    stats = pytest.importorskip("scipy.stats")
    for n, t in judge.T95.items():
        assert t == pytest.approx(stats.t.ppf(0.975, n - 1), abs=1e-12)


def flown(change=0, shift=0.0):
    rng = np.random.default_rng(0)
    f = {"return": rng.normal(-20, 5, 1000), "decisions": np.full(1000, 40), "end": np.tile([True, False], (1000, 1)),
         "counters": np.zeros((1000, 2), int), "crc": rng.integers(1, 2**32, (1000, 40), np.uint32)}
    f["counters"][:change, 1] += 1
    f["crc"][:change, 6] += 1
    f["return"] = f["return"] + shift
    return f


def test_rule_4():
    gap = 40.0
    assert judge.rule_4(flown(), flown(), gap)["words"] == "same"
    found = judge.rule_4(flown(), flown(change=10), gap)
    assert found["words"] == "same" and found["equal_flights"] == 990
    assert found["other_flights"][3] == {"seed": 3, "first_different_decision": 7}
    assert judge.rule_4(flown(), flown(change=11), gap)["words"] == "not the same"
    assert judge.rule_4(flown(), flown(), -1.0)["words"].startswith("not used")
    assert judge.rule_4(flown(), flown(shift=0.39), gap)["words"] == "same"
    assert judge.rule_4(flown(), flown(shift=0.41), gap)["words"] == "not the same"
    with pytest.raises(ValueError, match="1000"):
        judge.rule_4({"decisions": np.zeros(10)}, flown(), gap)


def test_the_number_of_steps():
    steps, noise = [100, 200, 300, 400, 500], np.random.default_rng(0).normal(0, 0.01, (5, 200))
    means = lambda *m: np.array(m, float)[:, None] + noise
    assert judge.rule_steps(steps, means(-60, -30, -21, -20.5, -20), -65)["N"] == 300          # 5 % of 45 = 2.25
    assert judge.rule_steps(steps, means(-60, -21, -30, -20.5, -20), -65)["N"] == 400          # a later fall counts
    assert judge.rule_steps(steps, means(-60, -30, -30, -10, -20), -65)["N"] == 400            # better is allowed
    assert judge.rule_steps(steps, means(-20, -20, -20, -20, -20), -65)["N"] == 100
    assert judge.rule_steps(steps, means(-60, -60, -60, -60, -66), -65)["N"] is None
    wide = means(-26, -26, -26, -26, -20)
    spread = np.random.default_rng(1).normal(0, 60, 200)
    wide[:4] += spread - spread.mean()                                                         # 2 standard errors: about 8
    assert judge.rule_steps(steps, wide, -65)["N"] == 100


def proof_files(folder, worse=0, other=0, low=0, **g4):
    """Write the files of a complete proof. worse: lower return of the port; other: different flights; low: lower return of all models."""
    seeds = range(2000, 2005)
    for s in ("bluesky", "port"):
        part = {"none": flown(shift=-45), "random": flown(shift=-80)}
        for trained in ("bluesky", "port"):
            for k in seeds:
                part[f"p8_descent_{trained}_seed{k}/final"] = flown(
                    change=other if s == "port" else 0, shift=0.01 * (k % 3) - low - (worse if trained == "port" else 0))
        swap_test.save(folder / f"p8_descent_swap_{s}_flights.npz", part, {"simulator": s, "first_seed": 0, "processor": "x"})
    swap_test.save(folder / "p8_descent_g4_flights.npz", {"p8_descent_bluesky_seed2000/final": flown(change=other, shift=0.02 - low)},
                   {"simulator": "port", "in_process": True, "first_seed": 0, "processor": "x", **g4})
    for k in seeds:
        (folder / f"p8_descent_seed{k}_pair.json").write_text(json.dumps(
            {"words": "error in the port" if other else "same", "first_difference": None, "weights_equal": not other,
             "compared_decisions": 100, "actions_differ_from_decision": None}))
    return list(judge.judge_proof("descent", seeds, folder)["words"].values())


def test_the_proof_from_files(tmp_path):
    """The whole path from files to words: a good port, one that learns less and flies differently, and settings that do not learn."""
    assert proof_files(tmp_path) == ["same", "learned", "learned", "same", "same", "reached"]
    assert proof_files(tmp_path, 9, 50) == ["error in the port", "learned", "learned", "not the same", "not the same", "not reached"]
    words = proof_files(tmp_path, low=60)
    assert words[:3] == ["same", "not learned", "not learned"] and all(w.startswith("not used") for w in words[3:])


@pytest.mark.parametrize("wrong", [{"in_process": False}, {"simulator": "bluesky"}, {"first_seed": 999}, {"processor": "y"}])
def test_a_wrong_g4_file_is_refused(tmp_path, wrong):
    with pytest.raises(SystemExit, match="G4"):
        proof_files(tmp_path, **wrong)


def test_the_pilot_from_files(tmp_path):
    def write(seed, last, **about):
        part = {"none": flown(shift=-45), "random": flown(shift=-80),
                **{f"p8_descent_port_seed{seed}/step_{n:08d}": flown(shift=s) for n, s in ((100, -30), (200, last), (300, 0))}}
        part = {k: {"return": v["return"][:200]} for k, v in part.items()}
        path = tmp_path / f"{seed}.npz"
        swap_test.save(path, part, {"env": "DescentEnv-v0", "simulator": "port", "first_seed": 2200, "flights": 200, **about})
        return path
    good = [write(2100, 0), write(2101, -10)]
    found = judge.judge_steps("DescentEnv-v0", good)
    assert found["N"] == 300 and [v["N"] for v in found["pilot_seeds"].values()] == [200, 300]
    for wrong in ({"first_seed": 0}, {"flights": 100}, {"env": "MergeEnv-v0"}, {"simulator": "bluesky"}):
        with pytest.raises(SystemExit, match="D77"):
            judge.judge_steps("DescentEnv-v0", [*good, write(2102, 0, **wrong)])


# ---- the speed script ----
def test_different_flights_give_no_factor():
    a = [[40, True, False, -10.0], [41, True, False, -11.0]]
    assert demo_speed.compare("MergeEnv-v0", a, a + a) == (True, 2, 0)
    assert not demo_speed.compare("MergeEnv-v0", a, [a[0], [41, True, False, -11.00001]])[0]
    assert not demo_speed.compare("MergeEnv-v0", a, [a[0], [40, True, False, -11.0]])[0]
    assert not demo_speed.compare("MergeEnv-v0", a, [])[0]
    cut = [[300, False, True, -5.0], [20, True, False, -3.0]]
    after = [cut[0], [25, True, False, -4.0]]
    assert demo_speed.compare("PlanWaypointEnv-v0", cut, after) == (True, 1, 1)
    assert not demo_speed.compare("MergeEnv-v0", cut, after)[0]


def test_personal_words_are_removed():
    computer = {"processor": "CPU of Ann", "memory_gb": 8, "bluesky": {"commit": "abc", "versions": {"numpy": "2.0+ann.1"}}}
    found = demo_speed.remove_personal(computer, {"ann"})
    assert "ann" not in json.dumps(found).lower() and found["memory_gb"] == 8 and found["bluesky"]["commit"] == "abc"


def test_the_result_file_of_a_computer_with_a_personal_name_and_a_bad_gpu(tmp_path, monkeypatch):
    """``main`` with made-up measurements: the name in the processor is removed, and a GPU that fails does not remove the CPU results."""
    name = Path.home().name

    def run(python, what, simulator, *args, threads=1, gpu=False):
        if what == "about":
            return {"versions": {"numpy": "2"}, "commit": "abc", "gpu": "a GPU" if simulator == "port" else None}
        if gpu:
            raise demo_speed.Failed(f"out of memory in /home/{name}")
        out = {"decisions_per_second": 10.0 if simulator == "bluesky" else 1000.0, "first_reset_and_3_steps_s": 1.0}
        return {**out, "import_s": 1.0, "reset_ms": 1.0, "flights": [[3, True, False, 1.0]]} if what == "single" else {**out, "import_and_make_s": 1.0}
    monkeypatch.setattr(demo_speed, "run", run)
    monkeypatch.setattr(demo_speed, "processor", lambda: f"CPU of {name}")
    monkeypatch.setattr(sys, "argv", ["x", "--bluesky-python", "a", "--port-python", "b", "--envs", "MergeEnv-v0", "--out", str(tmp_path)])
    assert demo_speed.main() == 0
    (path,) = tmp_path.iterdir()
    text = path.read_text()
    assert name.lower() not in text.lower() and "removed: it holds the name" in text
    whole = json.loads(text)["environments"]["MergeEnv-v0"]["whole_computer"]
    assert whole["gpu_error"] and whole["factor"] == 100 and {r["device"] for r in whole["rows"]} == {"cpu"}


def test_the_speed_script_runs_and_its_file_holds_no_personal_data(tmp_path):
    """The port also plays the part of BlueSky Gym here, through a small module with that name."""
    pytest.importorskip("stable_baselines3")
    (tmp_path / "bluesky_gym.py").write_text("from hijax_bluesky.gym import register_envs\n")
    done = subprocess.run([PY, str(SCRIPTS / "demo_speed.py"), "--bluesky-python", PY, "--port-python", PY, "--envs", "DescentEnv-v0",
                           "--seconds", "0.2", "--repeats", "1", "--out", str(tmp_path / "out")],
                          env={**os.environ, "PYTHONPATH": str(tmp_path)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    (path,) = (tmp_path / "out").iterdir()
    text = path.read_text()
    for word in (getpass.getuser(), socket.gethostname(), str(Path.home()), str(tmp_path)):
        assert word.lower() not in text.lower()
    found = json.loads(text)["environments"]["DescentEnv-v0"]
    assert found["one_episode_at_a_time_one_thread"]["same_flights"]
    assert {r["simulator"] for r in found["whole_computer"]["rows"]} == {"bluesky", "port"}
    assert "Nothing was sent" in done.stdout


def test_a_wrong_python_path_is_a_clear_error(tmp_path):
    done = subprocess.run([PY, str(SCRIPTS / "demo_speed.py"), "--bluesky-python", "/no/python", "--port-python", PY],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode and "/no/python cannot import bluesky_gym" in done.stderr and not list(tmp_path.iterdir())
