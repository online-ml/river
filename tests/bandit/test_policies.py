from __future__ import annotations

import copy
import importlib
import inspect
import random

import gymnasium as gym
import pytest

from river import bandit, metrics, stats
from tests.bandit.test_envs import _iter_envs


def test_ranking():
    class DummyMetric(metrics.base.Metric):
        def __init__(self):
            self.value = None

        def get(self):
            return self.value

        @property
        def bigger_is_better(self):
            return False

        def revert(self): ...

        def update(self): ...

        def works_with(self): ...

    class DummyPolicy(bandit.base.Policy):
        def __init__(self):
            super().__init__(reward_obj=DummyMetric())

        def _pull(self, arms): ...

    policy = DummyPolicy()
    policy._rewards[0].value = 0
    policy._rewards[1].value = 1
    policy._rewards[2].value = 2
    assert policy.ranking == [0, 1, 2]

    policy._rewards[0].value = 2
    policy._rewards[1].value = 1
    policy._rewards[2].value = 0
    assert policy.ranking == [2, 1, 0]

    policy._rewards[0].value = 0
    policy._rewards[1].value = 2
    policy._rewards[2].value = 1
    assert policy.ranking == [0, 2, 1]


def _simulate_pulls(policy, to_reward):
    rng = random.Random(42)
    pulls = []
    for _ in range(500):
        arm_id = policy.pull(range(3))
        y_true = rng.gauss(0, 1)
        y_pred = y_true + rng.gauss(0, [3, 0.5, 1][arm_id])
        policy.update(arm_id, *to_reward(y_true, y_pred))
        pulls.append(arm_id)
    return pulls


@pytest.mark.parametrize("burn_in", [0, 20])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "policy",
    [
        pytest.param(bandit.EpsilonGreedy(epsilon=0.1, seed=42), id="EpsilonGreedy"),
        pytest.param(bandit.UCB(delta=0.1, seed=42), id="UCB-0.1"),
        pytest.param(bandit.UCB(delta=1, seed=42), id="UCB-1"),
    ],
)
def test_minimizing_error_matches_maximizing_negative_error(policy, burn_in):
    minimize = policy.clone({"reward_obj": metrics.MAE(), "burn_in": burn_in})
    maximize = policy.clone({"reward_obj": stats.Mean(), "burn_in": burn_in})

    pulls = _simulate_pulls(minimize, lambda y_true, y_pred: (y_true, y_pred))

    assert pulls == _simulate_pulls(maximize, lambda y_true, y_pred: (-abs(y_true - y_pred),))
    assert max(range(3), key=pulls.count) == minimize.ranking[0] == 1


class RandomPolicy(bandit.base.Policy):
    def _pull(self, arm_ids):
        return random.choice(arm_ids)


def _iter_policies():
    for _, policy in inspect.getmembers(importlib.import_module("river.bandit"), inspect.isclass):
        for params in policy._unit_test_params():
            yield policy(**params)


@pytest.mark.parametrize(  # type: ignore[misc]
    "policy,env",
    [
        pytest.param(
            policy, env, id=f"{policy.__class__.__name__}-{env.unwrapped.__class__.__name__}"
        )
        # TODO: add simpler environments to test with
        for policy in _iter_policies()
        for env in _iter_envs()
    ],
)
@pytest.mark.skip(reason="flaky")  # type: ignore[misc]
def test_better_than_random_policy(policy: bandit.base.Policy, env: gym.Env):
    """Test that the policy is better than random."""
    n_trials = 30
    n_successes = 0

    for _ in range(n_trials):
        policy = policy.clone()
        random_policy = RandomPolicy()

        env_seed = random.randint(0, 2**32 - 1)
        env = copy.deepcopy(env)
        _ = env.reset(seed=env_seed)
        _ = env.action_space.seed(env_seed)

        random_env = copy.deepcopy(env)
        _ = random_env.reset(seed=env_seed)
        _ = random_env.action_space.seed(env_seed)

        policy_reward = 0.0
        random_reward = 0.0

        terminated, truncated = False, False

        arm_ids = list(range(env.action_space.n))  # type: ignore

        while not terminated and not truncated:
            arm_id = policy.pull(arm_ids)  # type: ignore
            observation, reward, terminated, truncated, info = env.step(arm_id)
            policy.update(arm_id, reward)
            policy_reward += float(reward)

            random_arm_id = random_policy.pull(arm_ids)  # type: ignore
            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = random_env.step(random_arm_id)
            random_policy.update(random_arm_id, reward)
            random_reward += float(reward)

        n_successes += policy_reward > random_reward

    assert n_successes > n_trials * 0.8
