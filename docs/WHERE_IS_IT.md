# Where is it? From BlueSky to hijax-bluesky

For people who know BlueSky Gym or BlueSky and look for the same code here. The left column is the original:
BlueSky Gym (branch `clean`, commit a76c3f6) and bluesky-simulator 1.1.1. The paths of the right column start at `src/hijax_bluesky/`.

## Four differences to know first

1. **The logic of an environment is in `tasks/`.** The files in `gym/envs/` have the names of BlueSky Gym, but only a few lines.
2. **There is no `bs.traf`.** The aircraft are arrays in a tuple (`kinematics.Aircraft`). A function gets the old state and gives
   the new one; nothing changes in place. Row 0 is the agent in the single-agent tasks.
3. **A scenario is made outside JAX.** `Task.generate` is NumPy code with the random numbers of BlueSky. `Task.reset` and `Task.step` are JAX.
4. **There are no stack commands.** `HDG KL001 90` is a call of `kinematics.heading_command`.

One environment step, in the original and here:

| BlueSky Gym | Here |
|---|---|
| `reset()` | `Task.generate` (scenario), then `Task.reset` |
| `_get_action()` | `Task.command` (competition: `env.apply_action`) |
| the loop over `bs.sim.step()` | `Task.fly`, in a loop inside `Task.step` (competition: `env.substep`) |
| `_get_obs()` | `observe` or `_observe` of the task, with the functions of `tasks/obs.py` |
| `_get_reward()`, `_get_info()` | inside `Task.step`; `Task.info` |
| `_render_frame()` | `render/scene.py` |

## BlueSky Gym

| Original | Here |
|---|---|
| `bluesky_gym/__init__.py` | `gym/__init__.py`: `register_envs`, `ENVS` |
| `bluesky_gym/envs/descent_env.py` | `tasks/vertical.py`: `DescentTask` |
| `bluesky_gym/envs/vertical_cr_env.py` | `tasks/vertical.py`: `VerticalCRTask` |
| `bluesky_gym/envs/plan_waypoint_env.py` | `tasks/plan_waypoint.py`: `PlanWaypointTask` |
| `bluesky_gym/envs/horizontal_cr_env.py` | `tasks/horizontal_cr.py`: `HorizontalCRTask` |
| `bluesky_gym/envs/sector_cr_env.py` | `tasks/sector_cr.py`: `SectorCRTask` |
| `bluesky_gym/envs/static_obstacle_env.py` | `tasks/static_obstacle.py`: `StaticObstacleTask` |
| `bluesky_gym/envs/merge_env.py` | `tasks/merge.py`: `MergeTask`, `distance_rules` |
| `bluesky_gym/envs/competition_env.py` | `tasks/competition.py`: `CompetitionTask`. Flight: `env.py`: `step`. Scores: `metrics.py`: `update`. Reward: `extras/base_reward.py`: `base_reward` |
| `bluesky_zoo/competition/competition.py` | the same files as for the single agent |
| `bluesky_zoo/sector_cr/sector_cr.py` | `tasks/sector_cr.py`: `SectorCRZooTask` |
| `bluesky_gym/envs/common/functions.py` | `tasks/gen.py`: `get_point_at_distance`, `random_point_on_circle`, `sort_points_clockwise`, `polygon_area`, `nm_to_latlong`, `euclidean_distance`, `get_hdg` |
| `bluesky_gym/utils/logger.py` | `gym/utils/logger.py`: `CSVLoggerCallback` |
| `core/actions.py`: `HeadingAction`, `SpeedAction`, `VerticalSpeedAction` | `kinematics.py`: `heading_command`, `speed_command`, `vertical_speed_command` |
| `core/observations.py` | `tasks/obs.py`: `drift_obs`, `airspeed_obs`, `altitude_obs`, `target_altitude_obs`, `runway_obs`, `waypoint_obs`, `intruder_obs`, `obstacle_obs`. Competition: `extras/observations.py`: `observe` |
| `core/tools.py`: `kwikqdrdist` | `geo.py`: `kwikqdrdist` |
| `core/scenario.py`: `ScenarioGenerator` | `scenario_gen.py`: `ScenarioGenerator` (a copy), `PaperScenarioGenerator` (corrected rules, not in BlueSky Gym) |
| `core/rendering.py` | `render/scene.py` (the shapes), `render/draw.py` (Pillow), `render/window.py` (pygame-ce) |

## BlueSky, the flight

| Original | Here |
|---|---|
| `traffic/traffic.py`: `Traffic.cre` | `kinematics.py`: `create` |
| `traffic/traffic.py`: `Traffic.update`, `update_airspeed`, `update_pos` | `kinematics.py`: `substep` (level flight), `substep_vertical` (climb and descent) |
| `traffic/traffic.py`: `Traffic.creconfs` | `tasks/gen.py`: `creconfs`, `conflict_vertical_speed` |
| `traffic/autopilot.py`: `Autopilot.update` | LNAV: `route.py`: `update`. Selected altitude: `kinematics.py`: `substep_vertical` |
| `traffic/route.py`: `direct`, `getnextwp` | `route.py`: `init`, `update` |
| `traffic/activewpdata.py`: `reached`, `calcturn` | `route.py`: `update`, `turn_distance` |
| `traffic/performance/openap/perfoap.py`: `OpenAP.update`, `calc_axmax` | `perf.py`: `update` (level flight), `update_vertical` |
| `traffic/performance/openap/perfoap.py`: `OpenAP.limits`, `_construct_v_limits` | `perf.py`: `limit_tas`, `limit_altitude`, `limit_vs`, `cas_limits`, `phase_cas_limits` |
| `traffic/performance/openap/thrust.py`: `tr_takeoff`, `inflight` | `perf.py`: `takeoff_thrust_ratio`, `cruise_max_thrust_ratio`, `inflight_thrust_ratio` |
| `traffic/performance/openap/phase.py`: `get_fixwing` | `perf.py`: `flight_phase` |
| `traffic/performance/openap/coeff.py` | `constants.py`: the values of the A320 only |
| `traffic/adsbmodel.py`: `ADSB.create` | `tasks/gen.py`: `new_aircraft` (only its random numbers, so that the next scenario is equal) |
| `tools/aero.py`: `vatmos`, `vcas2tas`, `vtas2cas`, `vtas2mach`, `vmach2tas` | `aero.py`, with the same names |
| `tools/geo/_geo.py`: `qdrdist`, `kwikqdrdist` | `geo.py`: `qdrdist`, `kwikqdrdist_compiled` (they copy the compiled C++ versions, which BlueSky uses) |
| `tools/geo/_geo.py`: `kwikpos` | `tasks/gen.py`: `kwikpos` |
| `tools/misc.py`: `degto180` | `geo.py`: `degto180` |
| `tools/areafilter.py`: `checkInside` | `polygon.py`: `point_in_polygon` |

`geo.py` has two functions for nearly the same distance. `kwikqdrdist` is that of `core/tools.py` (the score of the competition), and
`kwikqdrdist_compiled` is that of BlueSky (the observation). Their last bits differ, as in the original.

## Only here

| What | Where |
|---|---|
| Many episodes as one batch | `tasks/base.py`: `batch_step`; `gym/vector.py`; `extras/vector_env.py`; `extras/sb3_env.py` |
| Interface of a task, for a new environment | `tasks/base.py`: `Task` |
| float64 inside the calls of a wrapper | `extras/precision.py`: `float64` |
| Flight files and videos | `render/flight.py`, `render/fly.py`, `render/video.py` |

## Not here

- `bs.traf`, `bs.stack`, scenario files, plugins, the network and the user interface of BlueSky.
- Aircraft types other than the A320, other performance models, VNAV, speed and time constraints on a route.
- Conflict detection and resolution (`traffic/asas`), wind (`traffic/windsim.py`), turbulence, and noise of the ADS-B model.
- `WindFieldWrapper` and `NoisyObservationWrapper` of `bluesky_gym/wrappers`.
- In `core/actions.py`: discrete actions, `AltitudeAction`, `HeadingRateAction`, `AccelerationAction`, `VerticalAccelerationAction`.
- In `core/observations.py`: sorting of the intruders by time or distance at the closest point of approach.

## When BlueSky changes

1. Find the line of the change in the tables above, and change the function on the right.
2. Record the flights again with the Python of BlueSky Gym: `scripts/record_golden.py` (competition), `scripts/record_golden_gym.py` (tasks),
   `scripts/record_vertical.py` (descent and vertical_cr), `scripts/record_api.py` (calls), `scripts/record_render.py` (pictures).
3. Run `uv run pytest -q tests`. The tests compare each value with the records, and a limit is never changed to make a test pass.

The measured differences are in `BLUESKY_DIFFERENCES.md`, and the reason of each decision is in `DECISIONS.md`.

License: BlueSky has the MIT license and this package the GNU LGPL v3. Code can go from BlueSky to here. Code that was written here
cannot go back into BlueSky under the MIT license without the permission of its author.

`tests/test_docs.py` checks that each name of the right columns exists.
