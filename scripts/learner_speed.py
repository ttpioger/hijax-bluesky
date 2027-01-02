"""Speed of the SAC learner of merge, without a simulator: a dummy gives made-up numbers, so nothing is learned. (D88)

    python scripts/learner_speed.py <case> [steps]      cases: base threads2 fused compile gpu sbx

Prints ms per step of ``learn()`` after the warm-up: choose the action, store the step, one update. Add the time of the simulator.
Also prints a checksum of the weights at the end: two runs of one case give the same value only if the learner can be repeated
exactly, which rule 1 of the proof (D84) needs. Same settings as ``train_pair.py``. ``sbx`` needs a Python with SBX.
"""
import hashlib
import sys
import time

import gymnasium as gym
import numpy as np
case, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
SIZES = dict(airspeed=1, cos_drift=1, cos_track=5, faf_reached=1, intruder_distance=5, sin_drift=1, sin_track=5, vx_r=5, vy_r=5, waypoint_distance=1, x_r=5, y_r=5)
class Dummy(gym.Env):
    observation_space = gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, (n,), np.float64) for k, n in SIZES.items()})
    action_space = gym.spaces.Box(-1, 1, (2,), np.float64)
    def __init__(self):
        self.n, self.spent, rng = 0, 0.0, np.random.default_rng(0)
        self.data = [{k: rng.normal(size=n) for k, n in SIZES.items()} for _ in range(997)]
        self.rewards = rng.normal(size=997) * 0.1 - 0.1
    def reset(self, seed=None, options=None): return self.data[self.n % 997], {}
    def step(self, action):
        self.n += 1
        return self.data[self.n % 997], float(self.rewards[self.n % 997]), self.n % 50 == 0, False, {}
WARM = 400
from stable_baselines3.common.callbacks import BaseCallback
class Clock(BaseCallback):
    def _on_step(self):
        if self.num_timesteps == WARM: self.t = time.perf_counter()
        return True
import torch
torch.set_num_threads(2 if case == "threads2" else 1)
kw = dict(learning_rate=3e-4, seed=0)
if case == "sbx":
    from sbx import SAC
    import jax; where = jax.default_backend()
else:
    from stable_baselines3 import SAC
    where = kw["device"] = "cuda" if case == "gpu" else "cpu"
    if case == "fused": kw["policy_kwargs"] = dict(optimizer_kwargs=dict(fused=True))
model = SAC("MultiInputPolicy", Dummy(), **kw)
if case == "compile":
    model.critic.compile(); model.critic_target.compile(); model.actor.action_log_prob = torch.compile(model.actor.action_log_prob)
clock = Clock()
model.learn(steps, callback=clock)
ms = (time.perf_counter() - clock.t) / (steps - WARM) * 1000
total = hashlib.sha256()
if case != "sbx":
    for name, value in sorted(model.policy.state_dict().items()):
        total.update(name.encode() + value.detach().cpu().numpy().tobytes())
print(f"{case:9s} on {where}: {ms:6.2f} ms per step, {model._n_updates} updates, weights {'not checked' if case == 'sbx' else total.hexdigest()[:12]}")
