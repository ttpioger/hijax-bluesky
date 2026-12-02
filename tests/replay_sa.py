"""Replay of a recorded SA episode (one agent, intruders on routes). Tests 3 and 4.

Aircraft 0 is the agent. The others are the intruders. A name in the tally has
the prefix ``agent/`` (test 3) or ``intruder/`` (test 4).
"""

from functools import partial

import jax
import numpy as np

from hijax_bluesky import env
from hijax_bluesky.extras.base_reward import base_reward
from replay import AUX, COPIES, METRIC_FIELDS, STATE, Tally, metric_matrix, setup

GROUPS = {"agent": slice(0, 1), "intruder": slice(1, None)}


def replay_sa(d, mode, **sizes):
    """Replay one SA episode. Give a ``Tally`` of the differences to BlueSky.

    - mode "eager": plain JAX, one second at a time. Each second is compared.
    - mode "second": as "eager", but each function is compiled (``jit``).
    - mode "jit": ``jit`` of ``env.step``. The comparison is at the end of each decision.

    The route flag (``swlnav``) and the active waypoint are compared from second 1:
    BlueSky runs the ``ADDWPT`` commands at the start of the first second, the
    port sets the route at the reset.
    """
    d = {name: d[name] for name in d.files}    # an npz file unpacks an array at each access
    sc, params, weights = setup(d, **sizes)
    n = d["lat"].shape[1]
    assert d["metrics"].shape[1] == 1 and d["alive"].all()
    tally = Tally()

    reset, substep, apply_action = env.reset, env.substep, env.apply_action
    end_decision, reward = env.end_decision, partial(base_reward, weights=weights)
    step = jax.jit(partial(env.step, params=params))
    if mode != "eager":
        substep, apply_action, end_decision = (
            jax.jit(partial(f, params=params)) for f in (substep, apply_action, end_decision))
        reset, reward = partial(jax.jit(partial(reset, params=params))), jax.jit(reward)
    else:
        substep, apply_action, end_decision, reset = (
            partial(f, params=params) for f in (substep, apply_action, end_decision, reset))

    def compare(state, k, aux=None):
        for group, cols in GROUPS.items():
            for name in STATE:
                tally.close(f"{group}/{name}", np.asarray(getattr(state.ac, name))[:n][cols],
                            d[name][k][cols])
            for name, src in COPIES.items():
                tally.close(f"{group}/{name}", np.asarray(getattr(state.ac, src))[:n][cols],
                            d[name][k][cols])
            if aux is not None:
                for name, get in AUX.items():
                    tally.close(f"{group}/{name}", np.asarray(get(aux))[:n][cols], d[name][k][cols])
        if k >= 1:
            lnav = state.lnav
            tally.exact("intruder/swlnav", np.asarray(lnav.on)[:n], d["swlnav"][k] == 1)
            tally.exact("intruder/actwp_lat", np.asarray(lnav.wp_lat)[:n], d["actwp_lat"][k])
            tally.exact("intruder/actwp_lon", np.asarray(lnav.wp_lon)[:n], d["actwp_lon"][k])
        got, want = metric_matrix(state, 1), d["metrics"][k][:, 1:]
        for j, name in enumerate(METRIC_FIELDS):
            tally.exact(name, got[:, j], want[:, j])
        rest = np.stack([np.asarray(getattr(state.metrics, f), float)[1:] for f in METRIC_FIELDS])
        tally.exact("intruder/counters", rest, 0.0)

    state = reset(sc)
    alive0 = np.asarray(state.alive)
    assert alive0[:n].all() and not alive0[n:].any()
    compare(state, 0)

    total = 0.0
    n_decisions = d["actions"].shape[0]
    for t in range(n_decisions):
        action = np.zeros((sc.ac_mask.shape[0], 2))    # a new array: never change one given to jit
        action[0] = d["actions"][t]
        k0, k1 = int(d["decision_start_second"][t]), int(d["decision_end_second"][t])
        tally.exact("alive", np.asarray(state.alive)[:n], True)
        if mode == "jit":
            state, events, done = step(state, sc, action)
            compare(state, k1)
        else:
            before = state
            state = apply_action(state, sc, action)
            for k in range(k0 + 1, k0 + 1 + params.action_frequency):
                flew = bool(np.asarray(state.alive)[0])
                tally.exact("flies", flew, k <= k1)
                state, aux = substep(state, sc)
                if flew and k <= k1:
                    compare(state, k, aux)
            state, events, done = end_decision(before, state, sc)
        rew = float(np.asarray(reward(state, sc, events))[0])
        tally.exact("time", float(state.time), k1)
        tally.exact("terminated", bool(done.terminated[0]), d["terminated"][t] == 1)
        tally.exact("truncated", bool(done.truncated[0]), d["truncated"][t] == 1)
        tally.exact("intruder/end_flags", np.asarray(done.terminated)[1:], False)
        tally.exact("intruder/end_flags", np.asarray(done.truncated)[1:], False)
        tally.close("reward", rew, d["rewards"][t])
        total += rew
        tally.close("total_reward", total, d["metrics"][k1][0, 0])
        tally.exact("episode_end", bool(done.episode), t == n_decisions - 1)
        tally.exact("episode_end", bool(np.asarray(state.alive).any()), t < n_decisions - 1)
    return tally
