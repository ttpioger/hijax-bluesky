"""The episode: reset, one simulator update, one decision.

One simulator update flies ``params.dt`` seconds (default 1; "second" in the
text below means one update). One decision is ``params.action_frequency`` updates.

Mirror of ``CompetitionZooEnv`` (``bluesky_zoo/competition/competition.py``,
all aircraft are agents) and of ``CompetitionEnv``
(``bluesky_gym/envs/competition_env.py``, one agent and intruders on routes),
without observations and without a reward. ``scenario.agent_mask`` tells
which aircraft are agents. An intruder follows its route, takes no action and
has no counters. The episode ends when no agent flies.

An aircraft that is not alive keeps its last state. Thus the state of an
aircraft that reached its goal is the state of the second of the capture.
"""

import jax
import jax.numpy as jnp
from jax import lax

from . import kinematics, metrics, route
from .types import Done, EnvParams, Events, State, check_params


def reset(scenario, params=EnvParams()):
    """Give the state at time 0. The counters hold the sample of time 0."""
    check_params(params)
    ac = kinematics.create(scenario.start_lat, scenario.start_lon, scenario.start_hdg,
                           scenario.start_cas, params.altitude)
    n, dtype = ac.lat.shape[0], ac.lat.dtype
    state = State(
        ac=ac,
        lnav=route.init(ac, scenario),
        alive=jnp.asarray(scenario.ac_mask, bool),
        time=jnp.zeros((), dtype),
        metrics=metrics.zeros(n, dtype),
        in_intrusion=jnp.zeros((n, n), bool),
        in_area=jnp.zeros((n, scenario.areas.shape[0]), bool),
        outside=jnp.zeros(n, bool),
    )
    return metrics.update(state, scenario, 0.0, params)


def apply_action(state, scenario, action, params=EnvParams()):
    """Give the commands of one decision to the alive agents.

    action: [N, 2] in [-1, 1]. Column 0 = heading, column 1 = speed.
    The rows of intruders and of padding aircraft are not used.
    """
    ac = state.ac
    commanded = state.alive & scenario.agent_mask
    action = jnp.asarray(action, ac.lat.dtype)
    ap_trk = kinematics.heading_command(ac.hdg, action[:, 0], params.d_heading)
    selspd = kinematics.speed_command(ac.cas, action[:, 1], params.d_speed)
    return state._replace(ac=ac._replace(ap_trk=jnp.where(commanded, ap_trk, ac.ap_trk),
                                         selspd=jnp.where(commanded, selspd, ac.selspd)))


def substep(state, scenario, params=EnvParams()):
    """Fly one update (``params.dt`` seconds). Give the new state and the values of this update (``Aux``).

    Order of the reference: route logic, fly, sample the metrics, then remove
    the agents that reached their goal. When the last agent is removed, the
    intruders stop too. With no alive aircraft, nothing changes.
    """
    check_params(params)
    act = state.alive
    new_lnav, ap_trk = route.update(state.lnav, state.ac, scenario)
    new_ac, aux = kinematics.substep(state.ac._replace(ap_trk=ap_trk), params.dt, params.altitude,
                                     params.perf)
    keep = lambda new, old: jnp.where(act, new, old)
    ac = jax.tree.map(keep, new_ac, state.ac)
    lnav = jax.tree.map(keep, new_lnav, state.lnav)
    time = state.time + jnp.any(act) * jnp.asarray(params.dt, state.time.dtype)
    state = metrics.update(state._replace(ac=ac, lnav=lnav, time=time), scenario, params.dt, params)
    alive = act & (state.metrics.waypoint_reached == 0)
    return state._replace(alive=alive & jnp.any(alive & scenario.agent_mask)), aux


def end_decision(before, state, scenario, params=EnvParams()):
    """Close one decision: give the state, the events and the end flags.

    before: the state at the start of the decision. state: after its seconds.
    """
    m0, m1 = before.metrics, state.metrics
    events = Events(
        reached=m1.waypoint_reached - m0.waypoint_reached,
        intrusion_time=m1.intrusion_time - m0.intrusion_time,
        new_intrusions=m1.intrusion_events - m0.intrusion_events,
        area_time=m1.time_in_restricted_area - m0.time_in_restricted_area,
        new_area_entries=m1.restricted_area_events - m0.restricted_area_events,
        outside_time=m1.time_outside_sector - m0.time_outside_sector,
        new_sector_exits=m1.sector_exit_events - m0.sector_exit_events,
        seconds=m1.flight_time - m0.flight_time,
    )
    time_up = state.time >= params.time_limit
    agent = jnp.asarray(scenario.agent_mask, bool)
    terminated = agent & before.alive & ~state.alive
    truncated = agent & state.alive & time_up
    alive = state.alive & ~time_up
    return state._replace(alive=alive), events, Done(terminated, truncated, ~jnp.any(alive))


def step(state, scenario, action, params=EnvParams()):
    """Do one decision (``params.action_frequency`` updates of ``params.dt`` seconds).

    Returns ``state, events, done``. A step on a finished episode changes nothing.
    """
    after = apply_action(state, scenario, action, params)
    after, _ = lax.scan(lambda s, _: (substep(s, scenario, params)[0], None), after, None,
                        length=params.action_frequency)
    return end_decision(state, after, scenario, params)
