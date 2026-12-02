"""The multi-agent episode: reset, one second, one decision.

Mirror of ``CompetitionZooEnv`` (``bluesky_zoo/competition/competition.py``)
without observations and without a reward. All aircraft are agents.

An aircraft that is not alive keeps its last state. Thus the state of an
aircraft that reached its goal is the state of the second of the capture.
"""

import jax
import jax.numpy as jnp
from jax import lax

from . import kinematics, metrics
from .constants import SIM_DT
from .types import Done, EnvParams, Events, State


def reset(scenario, params=EnvParams()):
    """Give the state at time 0. The counters hold the sample of time 0."""
    ac = kinematics.create(scenario.start_lat, scenario.start_lon, scenario.start_hdg,
                           scenario.start_cas, params.altitude)
    n, dtype = ac.lat.shape[0], ac.lat.dtype
    state = State(
        ac=ac,
        alive=jnp.asarray(scenario.ac_mask, bool),
        time=jnp.zeros((), dtype),
        metrics=metrics.zeros(n, dtype),
        in_intrusion=jnp.zeros((n, n), bool),
        in_area=jnp.zeros((n, scenario.areas.shape[0]), bool),
        outside=jnp.zeros(n, bool),
    )
    return metrics.update(state, scenario, 0.0, params)


def apply_action(state, action, params=EnvParams()):
    """Give the commands of one decision to the alive aircraft.

    action: [N, 2] in [-1, 1]. Column 0 = heading, column 1 = speed.
    """
    ac = state.ac
    action = jnp.asarray(action, ac.lat.dtype)
    ap_trk = kinematics.heading_command(ac.hdg, action[:, 0], params.d_heading)
    selspd = kinematics.speed_command(ac.cas, action[:, 1], params.d_speed)
    return state._replace(ac=ac._replace(ap_trk=jnp.where(state.alive, ap_trk, ac.ap_trk),
                                         selspd=jnp.where(state.alive, selspd, ac.selspd)))


def substep(state, scenario, params=EnvParams()):
    """Fly one second. Give the new state and the values of this second (``Aux``).

    Order of the reference: fly, sample the metrics, then remove the aircraft
    that reached their goal. With no alive aircraft, nothing changes.
    """
    act = state.alive
    new_ac, aux = kinematics.substep(state.ac, SIM_DT, params.altitude, params.perf)
    ac = jax.tree.map(lambda new, old: jnp.where(act, new, old), new_ac, state.ac)
    time = state.time + jnp.any(act) * jnp.asarray(SIM_DT, state.time.dtype)
    state = metrics.update(state._replace(ac=ac, time=time), scenario, SIM_DT, params)
    return state._replace(alive=act & (state.metrics.waypoint_reached == 0)), aux


def end_decision(before, state, params=EnvParams()):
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
    terminated = before.alive & ~state.alive
    truncated = state.alive & time_up
    alive = state.alive & ~time_up
    return state._replace(alive=alive), events, Done(terminated, truncated, ~jnp.any(alive))


def step(state, scenario, action, params=EnvParams()):
    """Do one decision (``params.action_frequency`` seconds).

    Returns ``state, events, done``. A step on a finished episode changes nothing.
    """
    after = apply_action(state, action, params)
    after, _ = lax.scan(lambda s, _: (substep(s, scenario, params)[0], None), after, None,
                        length=params.action_frequency)
    return end_decision(state, after, params)
