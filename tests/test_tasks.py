"""The task interface and the generic wrappers, with a task that is not the competition.

- ``ToyTask`` (``toy_task.py``) in each wrapper: ``TaskEnv``, ``TaskParallelEnv``,
  ``TaskVectorEnv``, ``TaskSB3VecEnv``, ``TaskZooSB3VecEnv``.
- The vector environment gives the values of the single wrapper, episode by episode: integers
  and flags exactly, float values to round-off (``RTOL``; ``vmap`` can change the last bits).
- Equal tasks share the compiled functions.

The tests of the competition wrappers (``test_gym.py``, ``test_zoo.py``, ``test_vector_env.py``,
``test_sb3_env.py``, ``test_batch_env.py``) check the competition task in the same wrappers.
"""
import jax
import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test  # noqa: E402

from hijax_bluesky.extras.gymnasium_env import CompetitionEnv, TaskEnv  # noqa: E402
from hijax_bluesky.extras.spaces import observation_space  # noqa: E402
from hijax_bluesky.extras.vector_env import TaskVectorEnv  # noqa: E402
from hijax_bluesky.extras.zoo import TaskParallelEnv  # noqa: E402
from hijax_bluesky.extras import zoo  # noqa: E402
from hijax_bluesky.extras.observations import OBS_KEYS  # noqa: E402
from hijax_bluesky.tasks import base  # noqa: E402
from hijax_bluesky.tasks.competition import CompetitionTask, make_task  # noqa: E402
from toy_task import ToyTask  # noqa: E402

RTOL = 1e-12       # round-off of float64, fixed before the first run of these tests


class FixedEnv(TaskEnv):
    """``TaskEnv`` with one given scenario."""

    def __init__(self, task, scenario):
        super().__init__(task)
        self._fixed = scenario

    def _new_scenario(self):
        return self._fixed


def test_toy_task_in_gymnasium_env():
    task = ToyTask()
    env = TaskEnv(task)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(1))
    assert env.action_space.shape == (1,)
    obs, info = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    assert list(obs) == ["position", "heading"] and all(np.array_equal(obs[k], again[k]) for k in obs)
    assert env.observation_space.contains(obs)
    assert info == {"total_reward": 0.0, "decisions": 0, "distance": 0.0}
    stop = int(env._arrays.stop[0])
    total, rng = 0.0, np.random.default_rng(0)
    for t in range(1, 20):
        action = rng.uniform(-1, 1, 1)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        assert env.observation_space.contains(obs)
        assert reward == -abs(action[0]) and info["total_reward"] == total
        assert type(info["decisions"]) is int and info["decisions"] == t
        # 2 updates of 5 s at the start speed (CAS 150 m/s at 350 m)
        assert info["distance"] == pytest.approx(t * 10.0 * float(env.state.ac.tas[0]), rel=RTOL)
        assert terminated == (t == stop) and truncated == (t == task.max_decisions and t < stop)
        if terminated or truncated:
            break
    assert t == min(stop, task.max_decisions)
    with pytest.raises(ValueError):
        TaskEnv(ToyTask(n_agents=2))
    with pytest.raises(ValueError, match="no picture"):
        TaskEnv(task, render_mode="human")
    env = TaskEnv(task, render_mode="rgb_array")          # Stable-Baselines3 asks for this mode by itself
    env.reset(seed=0)
    env.step(np.zeros(1))
    with pytest.raises(ValueError, match="no picture"):
        env.render()


def test_toy_vector_env_is_loop_of_single_envs():
    task = ToyTask()
    pool = task.make_pool(5, np.random.default_rng(1))
    venv = TaskVectorEnv(task, 3, pool=pool)
    with pytest.raises(RuntimeError):
        venv.step(np.zeros((3, 1)))
    assert venv.single_action_space.shape == (1,) and venv.action_space.shape == (3, 1)

    def single(i):
        env = FixedEnv(task, jax.tree.map(lambda a: a[venv.scenario_id[i]], pool))
        return env, env.reset()

    def same(got, want):
        if np.asarray(want).dtype.kind == "f":
            return np.allclose(got, want, rtol=RTOL, atol=0.0)
        return np.array_equal(got, want)

    obs, info = venv.reset(seed=4)
    envs = [single(i) for i in range(3)]
    for i, (_, (o, f)) in enumerate(envs):
        assert all(same(obs[k][i], o[k]) for k in o) and all(same(info[k][i], f[k]) for k in f)
    envs = [e for e, _ in envs]
    rng, n_ended = np.random.default_rng(2), 0
    for t in range(25):
        actions = rng.uniform(-1, 1, (3, 1))
        obs, reward, terminated, truncated, info = venv.step(actions)
        assert venv.observation_space.contains(obs)
        for i in range(3):
            o, r, ter, tru, f = envs[i].step(actions[i])
            assert same(reward[i], r) and terminated[i] == ter and truncated[i] == tru, (t, i)
            if ter or tru:
                n_ended += 1
                assert info["_final_obs"][i] and info["_final_info"][i]
                assert all(same(info["final_obs"][i][k], o[k]) for k in o), (t, i)
                assert all(same(info["final_info"][k][i], f[k]) for k in f), (t, i)
                envs[i], (o, f) = single(i)             # the vector environment started a new episode
            assert all(same(obs[k][i], o[k]) for k in o), (t, i)
            assert all(same(info[k][i], f[k]) for k in f), (t, i)
    assert n_ended >= 9, "the test must see ends of episodes"
    assert len(set(venv.scenario_id.tolist()) | {0}) <= 5
    with pytest.raises(ValueError):
        TaskVectorEnv(ToyTask(n_agents=2), 3)


def test_toy_task_in_parallel_env():
    task = ToyTask(n_agents=3)
    parallel_api_test(TaskParallelEnv(task), num_cycles=60)
    env = TaskParallelEnv(task)
    obs, infos = env.reset(seed=5)
    assert env.agents == ["T0", "T1", "T2"] and list(obs) == env.agents
    stop = env._arrays.stop
    ended = {}
    for t in range(1, 10):
        flying = list(env.agents)
        obs, rewards, terminations, truncations, infos = env.step({a: np.full(1, 0.5) for a in flying})
        assert list(obs) == flying and all(rewards[a] == -0.5 for a in flying)
        for a in flying:
            assert infos[a]["decisions"] == t and infos[a]["total_reward"] == -0.5 * t
            if terminations[a] or truncations[a]:
                ended[a] = t
                assert a not in env.agents
        if not env.agents:
            break
    assert ended == {f"T{i}": min(int(stop[i]), task.max_decisions) for i in range(3)}
    with pytest.raises(ValueError):
        TaskParallelEnv(ToyTask(n_agents=1))


@pytest.mark.parametrize("flatten", [True, False])
def test_toy_task_in_sb3_envs(flatten):
    sb3_env = pytest.importorskip("hijax_bluesky.extras.sb3_env")
    # single agent: the values of the vector environment
    task = ToyTask()
    pool = task.make_pool(5, np.random.default_rng(1))
    env = sb3_env.TaskSB3VecEnv(TaskVectorEnv(task, 3, pool=pool), flatten=flatten)
    ref = TaskVectorEnv(task, 3, pool=pool)
    env.seed(4)
    obs, (want, _) = env.reset(), ref.reset(seed=4)
    pack = (lambda o: np.concatenate([o["heading"], o["position"]], axis=-1)) if flatten else (lambda o: o)
    same = (lambda a, b: np.array_equal(a, b)) if flatten else (
        lambda a, b: all(np.array_equal(a[k], b[k]) for k in b))
    assert same(obs, pack(want))
    rng, n_done = np.random.default_rng(2), 0
    for t in range(20):
        actions = rng.uniform(-1, 1, (3, 1))
        obs, reward, done, infos = env.step(actions)
        want, w_reward, ter, tru, w_info = ref.step(actions)
        assert same(obs, pack(want)) and np.array_equal(reward, w_reward.astype(np.float32))
        assert np.array_equal(done, ter | tru)
        for i in range(3):
            if not done[i]:
                assert infos[i] == {}
                continue
            n_done += 1
            assert same(infos[i]["terminal_observation"], pack(w_info["final_obs"][i]))
            assert infos[i]["TimeLimit.truncated"] == bool(tru[i])
            assert infos[i]["decisions"] == w_info["final_info"]["decisions"][i]
    assert n_done >= 6

    # multi-agent: one row per agent
    task = ToyTask(n_agents=3)
    env = sb3_env.TaskZooSB3VecEnv(task, 2, n_scenarios=4, pool_seed=1, flatten=flatten)
    assert env.num_envs == 6
    env.seed(7)
    obs = env.reset()
    rows = (lambda o: o) if flatten else (lambda o: np.concatenate([o["heading"], o["position"]], axis=-1))
    assert rows(obs).shape == (6, 3) and np.all(rows(obs)[:, 0] > 0)
    waiting = np.zeros(6, bool)          # the agent ended, its episode did not
    total, n_done = np.zeros(6), 0
    for t in range(30):
        actions = rng.uniform(-1, 1, (6, 1))
        obs, reward, done, infos = env.step(actions)
        assert reward.dtype == np.float32 and done.dtype == bool
        assert not done[waiting].any() and np.all(reward[waiting] == 0)
        flying = ~waiting
        assert np.allclose(reward[flying], -np.abs(actions[flying, 0]).astype(np.float32))
        total += reward
        for i in np.flatnonzero(done):
            n_done += 1
            assert infos[i]["total_reward"] == pytest.approx(total[i], rel=1e-6)
            assert np.all(rows({k: v[None] for k, v in infos[i]["terminal_observation"].items()}
                               if not flatten else infos[i]["terminal_observation"][None])[:, 0] > 0)
        waiting |= done
        for b in range(2):
            episode = slice(3 * b, 3 * b + 3)
            if waiting[episode].all():                   # the episode ended: each row has a new episode
                waiting[episode] = False
                total[episode] = 0.0
        assert np.all(rows(obs)[waiting] == 0) and np.all(rows(obs)[~waiting, 0] > 0), t
    assert n_done >= 12


def test_equal_tasks_share_compiled_functions():
    a, b = make_task("sa", 11), make_task("sa", 11)
    assert a == b and hash(a) == hash(b) and a is not b
    assert base.compiled(a) is base.compiled(b)
    assert base.compiled_batch(a) is base.compiled_batch(b)
    other = make_task("sa", 11, episode_time_limit=200.0)
    assert other != a and base.compiled(other) is not base.compiled(a)
    first, second = CompetitionEnv(), CompetitionEnv()
    assert first._step_fn is second._step_fn and first._reset_fn is second._reset_fn
    assert ToyTask() == ToyTask() and base.compiled(ToyTask()) is base.compiled(ToyTask())
    # values that only the generator and the wrappers read are not in the key
    ma = make_task("ma", 10, agents=tuple("ABCDEFGHIJ"))
    paper = make_task("ma", 10, mode="paper", agents=tuple("KLMNOPQRST"), center=(40.0, 3.0))
    assert ma != paper and base.compiled(ma) is base.compiled(paper)
    assert base.compiled_batch(ma) is base.compiled_batch(paper)
    assert base.compiled_batch(make_task("ma", 10, agents=("A", "B"))) is not base.compiled_batch(ma)
    assert base.compiled(make_task("ma", 10, 4, agents=tuple("ABCDEFGHIJ"))) is not base.compiled(ma)


def test_competition_task_values():
    task = make_task("ma", 10, 5, agents=("A", "B"))
    assert isinstance(task, CompetitionTask) and task.n_slots == 10 and task.agents == ("A", "B")
    assert tuple(task.obs_spec) == OBS_KEYS
    assert observation_space(task) == zoo.observation_space(10, 5)
    assert task.obs_spec["x_r"][2] == 9 and task.obs_spec["obstacle_radius"] == (0.0, np.inf, 5)
    with pytest.raises(ValueError):
        make_task("xx", 10)
    with pytest.raises(ValueError):
        make_task("sa", 11, action_frequency=0)
    with pytest.raises(ValueError):
        base.stack([])
