# Measured differences between BlueSky and hijax-bluesky

State: 2026-12-31. All numbers are the largest absolute difference against recorded BlueSky episodes.
Number type: float64, except in section 6.

How to read this file:

- **Plain JAX**: the code runs without compilation. **`jit`**: the compiled code. Users fly with `jit`.
- **Equal** means difference 0. A dash means "not measured" or "no unit". Observations have no unit.
- `7.1e-15 deg` of latitude is less than 1 nanometre. `1e-9 deg` is about 0.1 millimetre.
- "Laptop" is the laptop CPU. "DAIC CPU" is the node CPU: the larger value of jobs 333704 (node gpu55)
  and 352992 (node gpu03) for the first six tasks, and of jobs 348045 (node gpu54, AVX-512) and 352992 for `descent` and
  `vertical_cr`. "DAIC GPU" is the larger value of jobs 333704 and 352992 (NVIDIA A40) for the first six tasks, and
  job 352992 for `descent` and `vertical_cr`.

## 1. Result

- The compared end flags, counters and intrusion counts are **equal**, on the CPU and on the GPU.
- The flight phase, the speed limits, the altitude and the altitude capture are equal on the CPU and on the GPU.
- The float values differ by round-off. The largest `jit` differences of all tasks:

| Value | Unit | Largest, CPU | Task | Largest, GPU (8 tasks) | Task |
|---|---|---|---|---|---|
| `lat` | deg | 3.6e-11 | merge | 3.0e-10 | merge |
| `lon` | deg | 4.8e-11 | competition | 1.1e-10 | merge |
| `hdg` | deg | 1.9e-08 | merge | 1.6e-07 | merge |
| `tas` | m/s | 9.8e-12 | competition | 6.3e-12 | sector_cr_ma |
| `cas` | m/s | 6.5e-12 | sector_cr_ma | 6.8e-12 | sector_cr_ma |
| `vs` | m/s | 4.3e-14 | vertical_cr | 5.7e-14 | vertical_cr |
| `distflown` | m | 1.0e-08 | competition | 7.1e-10 | sector_cr_ma |
| `selalt` | m | 7.3e-12 | descent | 0 | – |
| `drag` | N | 1.5e-09 | merge | 2.4e-09 | sector_cr_ma |
| `max_thrust` | N | 2.2e-09 | sector_cr_ma | 2.7e-09 | sector_cr_ma |
| `thrust` | N | 5.0e-09 | sector_cr_ma | 5.0e-09 | sector_cr_ma |
| `fuelflow` | kg/s | 4.0e-14 | sector_cr_ma | 4.0e-14 | sector_cr_ma |
| `reward` | – | 3.4e-14 | sector_cr | 3.0e-14 | sector_cr |
| `total_reward` | – | 4.6e-13 | competition | 1.1e-13 | sector_cr |

The large heading and position values come from intruders on a route. Near a waypoint, the round-off of the
bearing grows as 1 / distance.

## 2. Competition task (21 episodes, up to 3000 s)

Laptop CPU. Source: `README.md` and the project notes. No result file with one value per key exists.

| Value | Unit | Multi agent, `jit` (12 episodes) | Single agent, `jit`: agent (9 episodes) | Single agent, `jit`: intruders |
|---|---|---|---|---|
| Latitude | deg | 2.7e-13 | 5.7e-14 | 2.5e-11 |
| Longitude | deg | 3.6e-13 | 2.6e-14 | 4.8e-11 |
| Heading | deg | 1.4e-11 | 1.1e-12 | 1.0e-9 |
| TAS | m/s | 9.8e-12 | 2.4e-12 | 4.6e-13 |
| Distance flown | m | 1.0e-8 | 4.7e-10 | – |
| Reward of a decision | – | 7.5e-15 | 3.6e-15 | – |
| Total reward | – | 4.6e-13 | – | – |

- Equal at each second: counters, alive mask, end flags, time, route flag and active waypoint.
- Plain JAX, multi agent: same bits, except longitude 2.8e-17 deg (1 episode) and reward 9.9e-18 (3 episodes).
- Plain JAX, single agent: the agent has the same bits. Intruders: heading 6.6e-11 deg, longitude 4.3e-12 deg.
- 1000 episodes of seed 42, fly straight: the mean and the standard deviation of the 8 score metrics are equal
  (largest difference 1.1e-16), for single agent (1000 flights) and multi agent (10,000 flights).
- Trained policy, single agent, same laptop: 50 of 50 flights equal in the 8 metrics.
- JAX on the laptop against BlueSky on DAIC, 1000 episodes: means equal to 3 digits, 807 flights equal. BlueSky
  on the laptop shows the same differences in the first 50 episodes, so there this is a machine effect.

Observations with `jit`, largest differences:

| Multi agent | Difference | Single agent, intruder values | Difference |
|---|---|---|---|
| `sector_point_sin_bearing` | 4.7e-12 | `sin_track` | 1.7e-11 |
| `sector_point_cos_bearing` | 4.0e-12 | `vx_r`, `vy_r` | 1.6e-11 |
| `sin_track` | 3.9e-12 | `cos_track` | 1.3e-11 |
| `cos_track` | 3.2e-12 | `x_r` | 4.1e-12 |
| `cos_drift` | 5.9e-13 | `y_r` | 3.9e-12 |
| `obstacle_cos_bearing` | 5.7e-13 | `intruder_distance` | 2.9e-12 |
| `sin_drift` | 5.2e-13 | the agent's own values | below 6e-13 |
| `airspeed` | 4.8e-13 | | |
| `vx_r` | 3.1e-13 | | |
| distances and positions | below 2e-13 | | |
| `obstacle_radius` | 2.2e-16 | | |
| `inside_sector` | 0 | | |

GPU: the job compared the GPU with the laptop CPU, not with BlueSky directly (21 episodes, jobs 333704 and 352992). Counters and
flags are equal in 21 of 21. End state: latitude 2.3e-11 deg, longitude 3.8e-11 deg, heading 8.0e-10 deg,
TAS 8.6e-12 m/s, distance flown 2.3e-8 m. The DAIC CPU gives the same bits as the laptop CPU.

## 3. BlueSky Gym tasks, value by value

The column "Plain JAX" is from the laptop CPU. For `descent` and `vertical_cr` it also contains the DAIC CPU.
A value such as `lat` is the largest difference over all updates and all decision ends. `reset_` is the state
after the reset. A name with `times_distance` or `times_speed` is a weighted difference: the plain difference has
no upper limit when the distance or the relative speed goes to 0.

Decisions of `descent` and `vertical_cr` in plain JAX, on the recorded flight (136 episodes): reward, end flags and the
`descent` observation are equal. In `vertical_cr` a few intruder values differ by at most 4.4e-16
(`results/p5b_plain_decisions.json`); `obs_vy_r` differs by 1e-31 at most, only with an intruder at heading
-90.00000000000001 deg (D58). The tables below do not contain this check. A whole `step` without `jit` has
round-off too, because JAX compiles its `lax.scan`: TAS 1.3e-12 m/s, observation 2.8e-14 (largest measured, D57).

The `jit` columns of `descent` and `vertical_cr` for the laptop are from 104 episodes, before `lax.scan`. On 136 episodes,
with `lax.scan`, three values are larger: `obs_altitude` 4.4e-16 (both tasks), `obs_vz` 5.3e-15 and `obs_vz_difference` 2.8e-14
(`vertical_cr`; `results/p5b_scan_decisions.json`). The cause is the 32 more episodes, not `lax.scan`: the code before it gives
the same three values there (`results/p5_small_numbers.txt`).

### horizontal_cr (6 episodes)

Scenario: DAIC CPU: `wpt_lat` 7.1e-15 deg; DAIC GPU: `wpt_lat` 7.1e-15 deg; equal on the laptop.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `lat` | deg | 0 | 7.1e-14 | 7.1e-14 | 0 |
| `lon` | deg | 0 | 8.2e-15 | 8.2e-15 | 3.6e-15 |
| `hdg` | deg | 0 | 2.8e-13 | 2.8e-13 | 0 |
| `ap_trk` | deg | 0 | 2.8e-13 | 2.8e-13 | 0 |
| `distflown` | m | 0 | 2.3e-13 | 2.3e-13 | 0 |
| `tgt_hdg` | deg | 0 | 2.8e-13 | 2.8e-13 | 0 |
| `drag` | N | 0 | 7.3e-12 | 7.3e-12 | 0 |
| `max_thrust` | N | 0 | 2.9e-11 | 2.9e-11 | 2.9e-11 |
| `thrust` | N | 0 | 1.5e-11 | 1.5e-11 | 0 |
| `fuelflow` | kg/s | 0 | 2.2e-16 | 2.2e-16 | 1.1e-16 |
| `obs_x_r` | – | 2.5e-16 | 1.2e-14 | 1.2e-14 | 2.1e-15 |
| `obs_y_r` | – | 2.8e-17 | 1.3e-14 | 1.3e-14 | 2.1e-15 |
| `obs_vx_r` | – | 2.2e-16 | 3.4e-15 | 3.4e-15 | 6.7e-16 |
| `obs_vy_r` | – | 5.6e-17 | 3.2e-15 | 3.2e-15 | 3.3e-16 |
| `obs_cos_track` | – | 3.3e-16 | 3.3e-13 | 3.3e-13 | 2.8e-14 |
| `obs_sin_track` | – | 3.3e-16 | 2.3e-15 | 2.3e-15 | 4.6e-16 |
| `obs_intruder_distance` | – | 1.1e-16 | 1.9e-14 | 1.9e-14 | 8.9e-16 |
| `obs_cos_drift` | – | 1.1e-16 | 2.6e-14 | 3.7e-14 | 3.7e-14 |
| `obs_sin_drift` | – | 0 | 2.2e-14 | 1.5e-13 | 1.5e-13 |
| `obs_waypoint_distance` | – | 4.4e-16 | 4.4e-14 | 4.4e-14 | 3.6e-15 |
| `obs_track_times_speed` | m/s | 3.5e-14 | 4.0e-13 | 4.0e-13 | 1.3e-13 |
| `obs_drift_times_distance` | m | 1.1e-11 | 9.0e-09 | 9.0e-09 | 9.3e-10 |
| `info_average_drift` | rad | 1.3e-15 | 3.6e-15 | 2.6e-14 | 2.7e-14 |
| `reward` | – | 0 | 2.6e-15 | 1.6e-14 | 1.6e-14 |
| `total_reward` | – | 0 | 1.1e-13 | 1.1e-13 | 5.9e-14 |
| `reward_times_distance` | reward × m | 0 | 8.9e-10 | 8.9e-10 | 9.7e-11 |
| `total_reward_times_distance` | reward × m | 0 | 9.5e-11 | 9.5e-11 | 7.4e-11 |
| `average_drift_times_distance` | m | 3.6e-10 | 6.9e-10 | 7.1e-10 | 7.2e-10 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_hdg`, `reset_tas`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `tas`, `cas`, `ax`, `selspd`, `ap_tas`, `tgt_tas`, `axmax`, `terminated`, `truncated`, `info_total_intrusions`.

### plan_waypoint (9 episodes)

Scenario: equal on each machine.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `lat` | deg | 0 | 7.8e-14 | 7.8e-14 | 0 |
| `lon` | deg | 0 | 1.1e-14 | 1.1e-14 | 8.9e-16 |
| `hdg` | deg | 0 | 4.5e-13 | 4.5e-13 | 0 |
| `ap_trk` | deg | 0 | 4.5e-13 | 4.5e-13 | 0 |
| `tgt_hdg` | deg | 0 | 4.5e-13 | 4.5e-13 | 0 |
| `drag` | N | 0 | 7.3e-12 | 7.3e-12 | 0 |
| `max_thrust` | N | 0 | 2.9e-11 | 2.9e-11 | 2.9e-11 |
| `thrust` | N | 0 | 1.5e-11 | 1.5e-11 | 0 |
| `fuelflow` | kg/s | 0 | 1.1e-16 | 1.1e-16 | 1.1e-16 |
| `obs_cos_drift` | – | 1.1e-16 | 3.2e-13 | 3.2e-13 | 1.9e-14 |
| `obs_sin_drift` | – | 5.0e-16 | 2.9e-13 | 2.9e-13 | 2.1e-14 |
| `obs_waypoint_distance` | – | 2.2e-16 | 1.2e-13 | 1.2e-13 | 1.6e-15 |
| `obs_drift_times_distance` | m | 2.2e-11 | 8.2e-09 | 8.2e-09 | 3.5e-10 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_hdg`, `reset_tas`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `tas`, `cas`, `ax`, `selspd`, `distflown`, `ap_tas`, `tgt_tas`, `axmax`, `terminated`, `truncated`, `obs_waypoint_status`, `info_waypoints_completed`, `reward`, `total_reward`.

### sector_cr (7 episodes)

Scenario: equal on each machine.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `lat` | deg | 0 | 7.1e-15 | 7.1e-15 | 7.1e-15 |
| `lon` | deg | 0 | 6.2e-15 | 6.2e-15 | 1.2e-14 |
| `hdg` | deg | 0 | 3.6e-12 | 3.6e-12 | 5.7e-12 |
| `tas` | m/s | 0 | 3.2e-12 | 3.2e-12 | 3.1e-12 |
| `cas` | m/s | 0 | 3.6e-12 | 3.6e-12 | 3.1e-12 |
| `ax` | m/s² | 0 | 3.7e-14 | 3.7e-14 | 2.8e-14 |
| `selspd` | m/s | 0 | 3.2e-12 | 3.2e-12 | 2.7e-12 |
| `ap_trk` | deg | 0 | 3.6e-12 | 3.6e-12 | 5.8e-12 |
| `distflown` | m | 0 | 2.3e-10 | 2.3e-10 | 5.8e-10 |
| `ap_tas` | m/s | 0 | 3.2e-12 | 3.2e-12 | 3.1e-12 |
| `tgt_hdg` | deg | 0 | 3.6e-12 | 3.6e-12 | 5.8e-12 |
| `tgt_tas` | m/s | 0 | 3.2e-12 | 3.2e-12 | 3.1e-12 |
| `drag` | N | 0 | 1.1e-09 | 1.1e-09 | 8.4e-10 |
| `max_thrust` | N | 0 | 1.1e-09 | 1.1e-09 | 1.0e-09 |
| `thrust` | N | 0 | 2.8e-09 | 2.8e-09 | 2.0e-09 |
| `fuelflow` | kg/s | 0 | 2.3e-14 | 2.3e-14 | 1.6e-14 |
| `axmax` | m/s² | 0 | 3.7e-14 | 3.7e-14 | 3.0e-14 |
| `obs_cos_drift` | – | 0 | 3.0e-13 | 3.0e-13 | 2.3e-13 |
| `obs_sin_drift` | – | 1.1e-16 | 1.6e-13 | 1.6e-13 | 2.5e-13 |
| `obs_airspeed` | – | 0 | 5.3e-13 | 5.3e-13 | 5.1e-13 |
| `obs_x_r` | – | 1.4e-17 | 6.3e-15 | 6.3e-15 | 1.0e-14 |
| `obs_y_r` | – | 3.5e-18 | 7.6e-15 | 7.6e-15 | 1.2e-14 |
| `obs_vx_r` | – | 0 | 6.6e-14 | 6.6e-14 | 1.1e-13 |
| `obs_vy_r` | – | 0 | 6.3e-14 | 6.3e-14 | 1.0e-13 |
| `obs_cos_track` | – | 1.1e-16 | 1.1e-11 | 1.1e-11 | 1.8e-11 |
| `obs_sin_track` | – | 1.1e-16 | 4.2e-12 | 4.2e-12 | 6.8e-12 |
| `obs_intruder_distance` | – | 1.4e-17 | 3.1e-15 | 3.1e-15 | 3.1e-15 |
| `obs_track_times_speed` | m/s | 2.1e-14 | 7.0e-12 | 7.0e-12 | 1.2e-11 |
| `obs_drift_times_distance` | m | 8.1e-12 | 4.0e-09 | 4.0e-09 | 6.8e-09 |
| `info_average_drift` | rad | 8.9e-16 | 6.2e-15 | 6.2e-15 | 6.4e-15 |
| `reward` | – | 0 | 3.4e-14 | 3.4e-14 | 3.0e-14 |
| `total_reward` | – | 0 | 5.7e-14 | 5.7e-14 | 1.1e-13 |
| `reward_times_distance` | reward × m | 0 | 4.1e-10 | 4.1e-10 | 6.9e-10 |
| `total_reward_times_distance` | reward × m | 0 | 4.0e-11 | 4.0e-11 | 4.8e-11 |
| `average_drift_times_distance` | m | 6.2e-11 | 4.1e-10 | 4.1e-10 | 4.5e-10 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_hdg`, `reset_tas`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `terminated`, `truncated`, `info_total_intrusions`.

### sector_cr_ma (6 episodes)

Scenario: equal on each machine.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `lat` | deg | 0 | 7.1e-15 | 7.1e-15 | 3.6e-14 |
| `lon` | deg | 0 | 8.0e-15 | 8.0e-15 | 7.5e-15 |
| `hdg` | deg | 0 | 1.5e-12 | 1.5e-12 | 3.1e-12 |
| `tas` | m/s | 0 | 6.2e-12 | 6.2e-12 | 6.3e-12 |
| `cas` | m/s | 0 | 6.5e-12 | 6.5e-12 | 6.8e-12 |
| `ax` | m/s² | 0 | 6.0e-14 | 6.0e-14 | 6.0e-14 |
| `selspd` | m/s | 0 | 5.7e-12 | 5.7e-12 | 6.0e-12 |
| `ap_trk` | deg | 0 | 1.2e-12 | 1.2e-12 | 3.1e-12 |
| `distflown` | m | 0 | 7.9e-10 | 7.9e-10 | 7.1e-10 |
| `ap_tas` | m/s | 0 | 6.0e-12 | 6.0e-12 | 6.3e-12 |
| `tgt_hdg` | deg | 0 | 1.2e-12 | 1.2e-12 | 3.1e-12 |
| `tgt_tas` | m/s | 0 | 6.1e-12 | 6.1e-12 | 6.3e-12 |
| `drag` | N | 0 | 1.5e-09 | 1.5e-09 | 2.4e-09 |
| `max_thrust` | N | 0 | 2.2e-09 | 2.2e-09 | 2.7e-09 |
| `thrust` | N | 0 | 5.0e-09 | 5.0e-09 | 5.0e-09 |
| `fuelflow` | kg/s | 0 | 4.0e-14 | 4.0e-14 | 4.0e-14 |
| `axmax` | m/s² | 0 | 6.0e-14 | 6.0e-14 | 6.0e-14 |
| `obs` | – | 8.9e-16 | 1.0e-12 | 1.0e-12 | 1.0e-12 |
| `obs_drift` | – | 3.5e-15 | 2.1e-14 | 2.1e-14 | 4.3e-14 |
| `obs_drift_times_distance` | m | 1.6e-09 | 1.1e-08 | 1.1e-08 | 2.1e-08 |
| `obs_track` | – | 3.3e-16 | 3.5e-13 | 3.5e-13 | 9.4e-13 |
| `obs_track_times_speed` | m/s | 5.6e-14 | 5.9e-12 | 5.9e-12 | 7.6e-12 |
| `info_total_reward` | – | 1.1e-13 | 1.1e-13 | 1.1e-13 | 1.1e-13 |
| `info_average_drift` | rad | 4.4e-16 | 6.1e-16 | 6.1e-16 | 7.2e-16 |
| `reward` | – | 4.4e-16 | 2.3e-15 | 2.3e-15 | 5.4e-15 |
| `reward_times_distance` | reward × m | 2.8e-10 | 1.4e-09 | 1.4e-09 | 2.6e-09 |
| `total_reward_times_distance` | reward × m | 1.0e-10 | 1.0e-10 | 1.0e-10 | 1.0e-10 |
| `average_drift_times_distance` | m | 2.2e-10 | 3.1e-10 | 3.1e-10 | 4.1e-10 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_hdg`, `reset_tas`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `terminated`, `truncated`, `info_total_intrusions`.

### static_obstacle (8 episodes)

Scenario: DAIC CPU: `wpt_lat` 7.1e-15 deg, `obs_lat` 7.1e-15 deg, `obs_vertices` 7.1e-15 deg; DAIC GPU: `wpt_lat` 7.1e-15 deg, `obs_lat` 7.1e-15 deg, `obs_vertices` 7.1e-15 deg; equal on the laptop.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `reset_hdg` | deg | 0 | 1.4e-14 | 2.6e-13 | 2.6e-13 |
| `reset_ap_trk` | deg | 0 | 1.4e-14 | 2.6e-13 | 2.6e-13 |
| `lat` | deg | 0 | 7.1e-15 | 7.1e-15 | 7.1e-15 |
| `lon` | deg | 0 | 2.3e-14 | 2.8e-14 | 2.4e-14 |
| `hdg` | deg | 0 | 2.8e-12 | 3.0e-12 | 2.0e-12 |
| `tas` | m/s | 0 | 3.2e-12 | 3.2e-12 | 3.1e-12 |
| `cas` | m/s | 0 | 3.6e-12 | 3.6e-12 | 3.1e-12 |
| `ax` | m/s² | 0 | 3.7e-14 | 3.7e-14 | 2.8e-14 |
| `selspd` | m/s | 0 | 3.2e-12 | 3.2e-12 | 2.7e-12 |
| `ap_trk` | deg | 0 | 2.8e-12 | 3.0e-12 | 2.0e-12 |
| `distflown` | m | 0 | 2.9e-10 | 2.9e-10 | 6.4e-10 |
| `ap_tas` | m/s | 0 | 3.2e-12 | 3.2e-12 | 3.1e-12 |
| `tgt_hdg` | deg | 0 | 2.8e-12 | 3.0e-12 | 2.0e-12 |
| `tgt_tas` | m/s | 0 | 3.2e-12 | 3.2e-12 | 3.1e-12 |
| `drag` | N | 0 | 1.1e-09 | 1.1e-09 | 8.4e-10 |
| `max_thrust` | N | 0 | 1.1e-09 | 1.1e-09 | 1.0e-09 |
| `thrust` | N | 0 | 2.8e-09 | 2.8e-09 | 2.0e-09 |
| `fuelflow` | kg/s | 0 | 2.3e-14 | 2.3e-14 | 1.6e-14 |
| `axmax` | m/s² | 0 | 3.7e-14 | 3.7e-14 | 3.0e-14 |
| `obs_cos_drift` | – | 2.8e-17 | 4.0e-14 | 5.5e-14 | 4.5e-14 |
| `obs_sin_drift` | – | 0 | 2.4e-14 | 2.5e-14 | 2.3e-14 |
| `obs_waypoint_distance` | – | 0 | 6.3e-15 | 1.1e-14 | 9.5e-15 |
| `obs_obstacle_distance` | – | 2.2e-16 | 9.4e-15 | 1.3e-14 | 1.2e-14 |
| `obs_obstacle_cos_bearing` | – | 3.9e-16 | 4.3e-14 | 4.7e-14 | 3.4e-14 |
| `obs_obstacle_sin_bearing` | – | 1.1e-16 | 4.6e-14 | 4.6e-14 | 3.1e-14 |
| `obs_obstacle_radius` | – | 0 | 1.1e-16 | 1.1e-16 | 1.1e-16 |
| `obs_drift_times_distance` | m | 3.8e-12 | 2.2e-09 | 3.0e-09 | 2.6e-09 |
| `info_average_drift` | rad | 6.9e-15 | 1.2e-14 | 1.2e-14 | 1.2e-14 |
| `reward` | – | 0 | 3.8e-16 | 5.3e-16 | 4.5e-16 |
| `total_reward` | – | 0 | 9.3e-15 | 9.3e-15 | 7.1e-15 |
| `reward_times_distance` | reward × m | 0 | 2.1e-11 | 2.9e-11 | 3.1e-11 |
| `total_reward_times_distance` | reward × m | 0 | 6.1e-12 | 6.1e-12 | 7.7e-12 |
| `average_drift_times_distance` | m | 1.0e-09 | 1.4e-09 | 1.4e-09 | 1.3e-09 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_tas`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_distflown`, `terminated`, `truncated`, `info_waypoint_reached`, `info_crashed`.

### merge

Laptop: 90 episodes, and for the decision values 320 more. DAIC: 10 episodes.

Scenario: DAIC CPU: `lat` 7.1e-15 deg; DAIC GPU: `lat` 7.1e-15 deg; equal on the laptop.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `reset_lat` | deg | 0 | 0 | 7.1e-15 | 7.1e-15 |
| `lat` | deg | 3.9e-13 | 3.6e-11 | 3.6e-11 | 3.0e-10 |
| `lon` | deg | 2.5e-14 | 1.3e-11 | 1.3e-11 | 1.1e-10 |
| `hdg` | deg | 1.1e-10 | 1.9e-08 | 1.9e-08 | 1.6e-07 |
| `tas` | m/s | 0 | 5.3e-12 | 3.7e-13 | 3.4e-13 |
| `cas` | m/s | 0 | 3.4e-12 | 8.8e-13 | 7.7e-13 |
| `selspd` | m/s | 0 | 3.1e-12 | 1.4e-14 | 1.4e-14 |
| `ap_trk` | deg | 1.1e-10 | 1.9e-08 | 1.9e-08 | 1.6e-07 |
| `distflown` | m | 0 | 4.5e-09 | 1.2e-10 | 5.8e-11 |
| `ap_tas` | m/s | 0 | 3.6e-12 | 8.0e-13 | 8.0e-13 |
| `tgt_hdg` | deg | 1.1e-10 | 1.9e-08 | 1.9e-08 | 1.6e-07 |
| `tgt_tas` | m/s | 0 | 3.6e-12 | 3.7e-13 | 3.4e-13 |
| `drag` | N | 0 | 1.5e-09 | 1.7e-10 | 8.7e-11 |
| `max_thrust` | N | 0 | 2.0e-10 | 8.0e-11 | 4.4e-11 |
| `thrust` | N | 0 | 1.5e-09 | 1.7e-10 | 8.7e-11 |
| `fuelflow` | kg/s | 0 | 1.3e-14 | 1.5e-15 | 8.9e-16 |
| `turndist` | m | 6.2e-11 | 5.9e-11 | 1.5e-11 | 9.5e-11 |
| `curlegdir` | deg | 1.2e-12 | 1.1e-12 | 3.0e-13 | 1.7e-12 |
| `intruder_heading_times_distance` | m | 5.9e-07 | 1.0e-06 | 1.5e-07 | 5.0e-07 |
| `intruder_position_after_route_end` | m | 1.1e-09 | 1.8e-09 | 7.1e-10 | 1.3e-09 |
| `obs_cos_drift` | – | 1.1e-16 | 1.1e-13 | 1.9e-15 | 1.0e-15 |
| `obs_sin_drift` | – | 5.6e-17 | 9.9e-14 | 2.0e-15 | 2.0e-15 |
| `obs_airspeed` | – | 0 | 5.3e-12 | 3.7e-13 | 3.4e-13 |
| `obs_waypoint_distance` | – | 1.1e-16 | 1.6e-14 | 4.4e-16 | 7.8e-16 |
| `obs_x_r` | – | 2.2e-16 | 1.2e-13 | 1.4e-15 | 4.2e-15 |
| `obs_y_r` | – | 1.2e-16 | 1.7e-13 | 1.5e-15 | 5.0e-15 |
| `obs_vx_r` | – | 2.5e-14 | 2.6e-11 | 1.6e-13 | 7.0e-13 |
| `obs_vy_r` | – | 4.2e-14 | 3.8e-11 | 5.7e-13 | 2.5e-12 |
| `obs_cos_track` | – | 1.7e-14 | 1.9e-11 | 5.2e-13 | 1.1e-12 |
| `obs_sin_track` | – | 1.6e-13 | 1.3e-11 | 3.5e-13 | 1.2e-12 |
| `obs_intruder_distance` | – | 4.4e-16 | 4.5e-13 | 3.1e-15 | 9.8e-15 |
| `obs_track_times_speed` | m/s | 6.3e-12 | 9.1e-10 | 2.8e-11 | 6.5e-11 |
| `obs_drift_times_distance` | m | 3.7e-11 | 6.7e-09 | 7.0e-10 | 6.7e-10 |
| `info_average_drift` | rad | 1.3e-15 | 7.9e-14 | 1.0e-15 | 5.0e-16 |
| `reward` | – | 0 | 1.4e-14 | 2.2e-16 | 2.2e-16 |
| `total_reward` | – | 0 | 7.3e-14 | 3.6e-15 | 3.6e-15 |
| `reward_times_distance` | reward × m | 0 | 6.7e-10 | 7.8e-11 | 7.6e-11 |
| `total_reward_times_distance` | reward × m | 0 | 3.4e-10 | 3.4e-11 | 3.0e-11 |
| `average_drift_times_distance` | m | 1.0e-10 | 3.4e-09 | 1.6e-10 | 5.9e-11 |

Equal (difference 0) in each column that has the value: `reset_lon`, `reset_hdg`, `reset_tas`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `reset_alt`, `reset_vs`, `reset_selalt`, `reset_selvs`, `ax`, `axmax`, `alt`, `vs`, `selalt`, `selvs`, `swlnav`, `actwp_lat`, `actwp_lon`, `swlastwp`, `swvnav`, `terminated`, `truncated`, `obs_faf_reached`, `info_faf_reach`, `info_total_intrusions`.

### descent

Laptop: 52 episodes. DAIC CPU: 12 episodes. DAIC GPU: 12 episodes.

Scenario: equal on each machine.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `reset_tas` | m/s | 0 | 3.1e-13 | 2.8e-14 | 2.8e-14 |
| `lat` | deg | 0 | 7.1e-15 | 0 | 0 |
| `tas` | m/s | 0 | 1.6e-12 | 1.6e-12 | 1.6e-12 |
| `cas` | m/s | 0 | 1.8e-12 | 1.8e-12 | 2.2e-12 |
| `ax` | m/s² | 0 | 1.5e-14 | 1.2e-14 | 1.1e-14 |
| `distflown` | m | 0 | 1.2e-10 | 5.8e-11 | 2.0e-10 |
| `vs` | m/s | 0 | 2.1e-14 | 2.1e-14 | 5.7e-14 |
| `selalt` | m | 0 | 7.3e-12 | 7.3e-12 | 0 |
| `ap_tas` | m/s | 0 | 4.5e-13 | 4.5e-13 | 4.5e-13 |
| `tgt_tas` | m/s | 0 | 1.6e-12 | 1.6e-12 | 1.6e-12 |
| `tgt_alt` | m | 0 | 1.8e-12 | 1.8e-12 | 0 |
| `tgt_vs` | m/s | 0 | 5.7e-14 | 5.7e-14 | 5.7e-14 |
| `drag` | N | 0 | 5.2e-10 | 4.5e-10 | 5.2e-10 |
| `max_thrust` | N | 0 | 6.3e-10 | 5.5e-10 | 7.6e-10 |
| `thrust` | N | 0 | 1.3e-09 | 1.0e-09 | 9.7e-10 |
| `fuelflow` | kg/s | 0 | 1.1e-14 | 8.6e-15 | 8.1e-15 |
| `axmax` | m/s² | 0 | 1.9e-14 | 1.7e-14 | 1.8e-14 |
| `obs_altitude` | – | – | 2.2e-16 | 2.2e-16 | 2.2e-16 |
| `obs_vz` | – | – | 3.1e-15 | 3.1e-15 | 2.2e-15 |
| `obs_target_altitude` | – | – | 1.1e-16 | 0 | 0 |
| `obs_runway_distance` | – | – | 7.2e-15 | 1.7e-16 | 5.6e-17 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_hdg`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `reset_alt`, `reset_vs`, `reset_selalt`, `reset_selvs`, `lon`, `hdg`, `selspd`, `ap_trk`, `alt`, `selvs`, `tgt_hdg`, `phase`, `vmin`, `vmax`, `ap_vs`, `swaltsel`, `vs_signs`, `terminated`, `truncated`, `info_final_altitude`, `reward`, `total_reward`.

### vertical_cr

Laptop: 52 episodes. DAIC CPU: 12 episodes. DAIC GPU: 12 episodes.

Scenario: equal on each machine.

| Value | Unit | Plain JAX | `jit`, laptop CPU | `jit`, DAIC CPU | `jit`, DAIC GPU |
|---|---|---|---|---|---|
| `reset_tas` | m/s | 0 | 3.7e-13 | 2.8e-14 | 2.8e-14 |
| `lon` | deg | 1.7e-15 | 2.3e-14 | 1.6e-15 | 1.6e-14 |
| `tas` | m/s | 0 | 1.6e-12 | 1.6e-12 | 1.6e-12 |
| `cas` | m/s | 0 | 1.8e-12 | 1.8e-12 | 2.2e-12 |
| `ax` | m/s² | 0 | 1.5e-14 | 1.2e-14 | 1.1e-14 |
| `distflown` | m | 0 | 4.1e-10 | 8.7e-11 | 2.9e-10 |
| `vs` | m/s | 0 | 4.3e-14 | 4.3e-14 | 5.7e-14 |
| `selalt` | m | 0 | 7.3e-12 | 7.3e-12 | 0 |
| `ap_tas` | m/s | 0 | 4.5e-13 | 4.5e-13 | 4.5e-13 |
| `tgt_tas` | m/s | 0 | 1.6e-12 | 1.6e-12 | 1.6e-12 |
| `tgt_alt` | m | 0 | 1.8e-12 | 1.8e-12 | 0 |
| `tgt_vs` | m/s | 0 | 5.7e-14 | 5.7e-14 | 7.1e-14 |
| `drag` | N | 0 | 5.2e-10 | 4.5e-10 | 5.2e-10 |
| `max_thrust` | N | 0 | 6.1e-10 | 5.5e-10 | 5.5e-10 |
| `thrust` | N | 0 | 1.3e-09 | 1.0e-09 | 9.7e-10 |
| `fuelflow` | kg/s | 0 | 1.1e-14 | 8.6e-15 | 8.1e-15 |
| `axmax` | m/s² | 0 | 1.9e-14 | 1.7e-14 | 1.8e-14 |
| `obs_altitude` | – | – | 2.2e-16 | 2.2e-16 | 2.2e-16 |
| `obs_vz` | – | – | 3.1e-15 | 3.1e-15 | 2.7e-15 |
| `obs_target_altitude` | – | – | 1.1e-16 | 0 | 0 |
| `obs_runway_distance` | – | – | 1.0e-15 | 6.1e-16 | 1.7e-15 |
| `obs_x_r` | – | – | 1.7e-15 | 4.4e-16 | 1.2e-15 |
| `obs_y_r` | – | – | 6.1e-16 | 6.1e-16 | 5.1e-16 |
| `obs_vx_r` | – | – | 1.0e-14 | 8.9e-15 | 1.0e-14 |
| `obs_vy_r` | – | – | 4.7e-15 | 2.2e-16 | 1.1e-15 |
| `obs_cos_track` | – | – | 7.5e-15 | 6.0e-15 | 4.4e-15 |
| `obs_sin_track` | – | – | 3.9e-15 | 3.4e-15 | 3.0e-15 |
| `obs_intruder_distance` | – | – | 3.3e-15 | 4.4e-16 | 2.4e-15 |
| `obs_altitude_difference` | – | – | 4.4e-16 | 4.4e-16 | 4.4e-16 |
| `obs_vz_difference` | – | – | 1.4e-14 | 1.4e-14 | 1.4e-14 |
| `obs_track_times_speed` | m/s | – | 1.2e-12 | 1.0e-12 | 8.6e-13 |

Equal (difference 0) in each column that has the value: `reset_lat`, `reset_lon`, `reset_hdg`, `reset_cas`, `reset_ax`, `reset_selspd`, `reset_ap_trk`, `reset_distflown`, `reset_alt`, `reset_vs`, `reset_selalt`, `reset_selvs`, `lat`, `hdg`, `selspd`, `ap_trk`, `alt`, `selvs`, `tgt_hdg`, `phase`, `vmin`, `vmax`, `ap_vs`, `swaltsel`, `vs_signs`, `terminated`, `truncated`, `info_total_intrusions`, `info_final_altitude`, `reward`, `total_reward`.

## 4. One update and single functions (`jit`; plain JAX has the same bits except where noted)

| Check | Largest difference |
|---|---|
| Speed conversions and speed limits | 2.9e-12 m/s |
| Distance functions | 5.7e-14 NM |
| Point in polygon, 72,000 points | 0 |
| 77 aircraft, 120 s: TAS / heading / longitude / latitude | 1.5e-12 m/s / 1.3e-13 deg / 8.9e-16 deg / 0 |
| 77 aircraft, 120 s: distance flown / thrust | 4.6e-11 m / 6.3e-10 N |
| Heading and speed command formulas, 25,071 commands | 0 (plain JAX) |
| Scenario starts, `descent` 1,000 and `vertical_cr` 3,060 resets | 0 |

Plain JAX, exception above 35,000 ft: maximum thrust, 2.6e-16 relative, 1 case of 7,202. `jnp.log` and `jnp.exp`
differ from NumPy in the last bit there. In 70,000 random cases: maximum thrust in 14, 3.0e-16 relative at most. Also pressure,
density, drag, thrust, fuel flow and the speed targets, in 1 to 8 cases each, nearly all above 11,000 m, 9.4e-16 relative at most
(`results/p5_small_numbers.txt`, D42). Per-value results of the vertical update: `results/p5a_vertical_measure.txt`.

## 5. Differences in behaviour (not round-off)

| Point | BlueSky | hijax-bluesky |
|---|---|---|
| Heading command between -1e-4 and 1e-4 deg, not 0 | Rejects the text (`5e-05`) and keeps the old target | Turns to the new target |
| Two resets with no update between them (merge) | Keeps the old route commands; an intruder can get a third waypoint | Starts a new route with two waypoints |
| Start of an episode after a stopped one (`descent`, `plan_waypoint`), also with `reset(seed=...)` | Starts with the old aircraft | Always a new aircraft |
| `reset(seed=n)` in the Gym tasks and the multi-agent `sector_cr` | Does not fix the scenario: it comes from the global `random` and `numpy.random` | Gives the scenario of BlueSky after `random.seed(n)` and `np.random.seed(n)` |
| Actions in float32, multi-agent `sector_cr` | Multiplied in float32: the heading command moves by 9.5e-7 deg at most (1,000,000 random actions) | Multiplied in float64 |
| Type of the reward, `terminated` and `total_reward` | Python or NumPy numbers, sometimes an integer | Python float and bool |
| `gymnasium.make_vec` | Separate environments, `NEXT_STEP` auto-reset, a new scenario at each reset | One batch, `SAME_STEP`, one of 256 scenarios (`vectorization_mode="sync"`: as BlueSky Gym) |
| Pictures | Drawn with pygame | The same shapes, drawn with Pillow: pixels at the edges of the shapes can differ (at most 0.37 % of the pixels in 28 pictures) |
| `render()` with `"rgb_array"` | A picture in the competition only, None or a `NotImplementedError` in the others | A picture in each environment |
| `render()` before `reset()` | Another error, or None | `RuntimeError` |
| Goal captured in the second of the time limit (single agent) | `terminated` and `truncated` | The core gives only `terminated`; the Gymnasium wrapper gives both |
| Two equal distances in the observation order | No fixed order (`argsort`) | The lower index comes first |
| More areas than observation slots | Drops the farthest areas | Raises an error |
| More than 32 aircraft in single-agent `sector_cr` | Accepts them | Raises an error |
| `average_drift` | NumPy mean | Sum divided by count (round-off difference) |
| `final_altitude` / `faf_reached` | Integer | Float |
| Scenario on a CPU with AVX-512 | NumPy `arcsin` moves the last bit | The same on the same node; 7.1e-15 deg against a laptop record |

Not ported: text commands, plugins, conflict detection, wind, turbulence, aircraft types other than the A320.

## 6. float64 against float32

float32 is not a fidelity mode: do not expect the flights or the score of BlueSky. Use float64 to compare with
BlueSky and for each reported result.

21 recorded BlueSky episodes of the competition task (up to 3000 s), `jit`, laptop CPU:

| Largest difference to BlueSky | float64 | float32 |
|---|---|---|
| Position, multi agent | 3.6e-13 deg (about 0.04 micrometre) | 0.0019 deg (about 210 m) |
| Position, single agent: the agent | 5.7e-14 deg | 0.0015 deg |
| Position, single agent: intruders on a route | 4.8e-11 deg (about 5 micrometres) | 0.034 deg (about 2.5 km) |
| Heading, multi agent | 1.4e-11 deg | 0.014 deg |
| Heading, single agent: the agent | 1.1e-12 deg | 0.0055 deg |
| Heading, single agent: intruders on a route | 1.0e-9 deg | 1.7 deg |
| True airspeed, multi agent | 9.8e-12 m/s | 0.051 m/s |
| Distance flown, multi agent | 1.0e-8 m | 180 m |
| Multi-agent episodes with different counters | 0 of 12 | 8 of 12 |
| Single-agent episodes with different counters | 0 of 9 | 1 of 9 |

In float32, the goal capture also differs for 3 aircraft (3 multi-agent episodes), and the end differs in 1
single-agent episode. The Gym tasks (section 3) were not measured in float32.

Merge flown longer than its 50 decisions (`max_episode_steps=-1`, seed 3, action 0, `jit`): up to decision 50 the
observation differs by 1e-13 at most, at decision 90 by 3.6e-10. An intruder passes the end of its route at decision 49
with a heading difference of 1.9e-8 deg, and then flies away from the position of BlueSky. End flags, reward and counters
stay equal (`scratch/p6/merge_long.py`, not in git).

## 7. Not measured

- The plain JAX decisions of `descent` and `vertical_cr` on a GPU. (The change to `lax.scan`, D57, is measured on the laptop,
  `results/p5b_scan_decisions.json`, and on a CPU with AVX-512, `results/p5b_daic_cpu_353496.json`: there each value is
  exactly that of job 348045, before the change.)
- Multi agent with a trained policy. A policy trained in float32 and tested in float64.

## 8. Sources

`results/`: `gym_tasks_laptop_cpu_2026-12-27_p4.json`, `gym_tasks_daic_cpu_333704.json`, `gym_tasks_daic_gpu_333704.json`,
`gym_tasks_daic_cpu_352992.json`, `gym_tasks_daic_gpu_352992.json`, `fingerprint_compare_352992.txt`,
`p4_zero40_extended.json`, `p4_random40_extended.json`, `p4_seed364_limits.json` (320 merge episodes, maxima only),
`p5b_measure104.json`, `p5b_daic_cpu_348045.json`, `p5b_daic_cpu_353496.json`, `fingerprint_compare_333704.txt`,
`cross_sim_straight_{sa,ma}_seed42.json`. Also `README.md`, `docs/DECISIONS.md` and `tests/test_float32.py`.
