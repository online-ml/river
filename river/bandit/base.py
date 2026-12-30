from __future__ import annotations

import abc
import collections
import functools
import typing
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from river import base, compose, metrics, proba, stats, utils
from river.utils.rolling import BaseRolling, Rollable

__all__ = ["ArmID", "Policy", "ContextualPolicy", "RewardObj"]

ArmID = int | str
Context = dict[base.typing.FeatureName, typing.Any]
_Reward = (
    stats.base.Statistic[typing.Any]
    | metrics.base.Metric[typing.Any, typing.Any]
    | metrics.base.ClusteringMetric
    | proba.base.Distribution
)


class _RollableReward(Rollable, typing.Protocol):
    def clone(self, new_params: dict[str, typing.Any] | None = None) -> typing.Self: ...


RewardObj = _Reward | utils.Rolling[_RollableReward] | utils.TimeRolling[_RollableReward]


class _UpdatableReward(typing.Protocol):
    def update(self, *args: typing.Any, **kwargs: typing.Any) -> None: ...


class _ScoredReward(typing.Protocol):
    def get(self) -> float: ...


class _DistributionReward(typing.Protocol):
    @property
    def mode(self) -> float: ...


def _unwrap_reward(reward: RewardObj) -> _Reward:
    return typing.cast(_Reward, reward.obj) if isinstance(reward, BaseRolling) else reward


def _minimizes(reward: _Reward) -> bool:
    return isinstance(reward, metrics.base.BaseMetric) and not reward.bigger_is_better


def _clone_reward(reward: RewardObj, params: dict[str, typing.Any] | None = None) -> RewardObj:
    if isinstance(reward, (utils.Rolling, utils.TimeRolling)):
        obj = reward.obj.clone() if params is None else reward.obj.clone(params)
        if isinstance(reward, utils.Rolling):
            return reward._from_obj(obj, reward.window_size)
        return reward._from_obj(obj, reward.period)
    return reward.clone(params) if params is not None else reward.clone()


class Policy(base.Base, abc.ABC):
    """Bandit policy base class.

    Parameters
    ----------
    reward_obj
        The reward object used to measure the performance of each arm. This can be a metric, a
        statistic, or a distribution.
    reward_scaler
        A reward scaler used to scale the rewards before they are fed to the reward object. This
        can be useful to scale the rewards to a (0, 1) range for instance.
    burn_in
        The number of steps to use for the burn-in phase. Each arm is given the chance to be pulled
        during the burn-in phase. This is useful to mitigate selection bias.

    """

    _REQUIRES_UNIVARIATE_REWARD = False

    def __init__(
        self,
        reward_obj: RewardObj | None = None,
        reward_scaler: compose.TargetTransformRegressor | None = None,
        burn_in: int = 0,
    ) -> None:
        self.reward_obj: RewardObj = stats.Mean() if reward_obj is None else reward_obj
        self.reward_scaler = reward_scaler
        self.burn_in = burn_in
        self._rewards: collections.defaultdict[ArmID, RewardObj] = collections.defaultdict(
            functools.partial(_clone_reward, self.reward_obj)
        )
        self._n = 0
        self._counts: Counter[ArmID] = collections.Counter()

    def __post_init__(self) -> None:
        # It's only possible to use a reward scaler if the reward object is updated with univariate
        # reward values, because it manipulates the reward values directly.
        if self._REQUIRES_UNIVARIATE_REWARD or (
            self.reward_scaler
            and not (
                isinstance(self.reward_obj, proba.base.Distribution)
                or isinstance(self.reward_obj, stats.base.Univariate)
            )
        ):
            raise ValueError(
                "The reward object should be a distribution or a univariate statistic if a "
                "reward scaler is used."
            )

    def _reward_for_arm(self, arm_id: ArmID) -> _Reward:
        return _unwrap_reward(self._rewards[arm_id])

    def _best_arm(self, arm_ids: Iterable[ArmID]) -> ArmID:
        reward = _unwrap_reward(self.reward_obj)
        if isinstance(reward, proba.base.Distribution):
            distributions = typing.cast("Mapping[ArmID, _DistributionReward]", self._rewards)
            return max(arm_ids, key=lambda arm_id: distributions[arm_id].mode)
        best = min if _minimizes(reward) else max
        rewards = typing.cast("Mapping[ArmID, _ScoredReward]", self._rewards)
        return best(arm_ids, key=lambda arm_id: rewards[arm_id].get())

    def _arm_in_burn_in(self, arm_ids: Sequence[ArmID]) -> ArmID | None:
        for arm_id in arm_ids:
            if self._counts[arm_id] < self.burn_in:
                return arm_id
        return None

    @abc.abstractmethod
    def _pull(self, arm_ids: Sequence[ArmID]) -> ArmID: ...

    def pull(self, arm_ids: Sequence[ArmID]) -> ArmID:
        """Pull arm(s).

        This method is a generator that yields the arm(s) that should be pulled. During the burn-in
        phase, all the arms that have not been pulled enough times are yielded. Once the burn-in
        phase is over, the policy is allowed to choose the arm(s) that should be pulled. If you
        only want to pull one arm at a time during the burn-in phase, simply call
        `next(policy.pull(arms))`.

        Parameters
        ----------
        arm_ids
            The list of arms that can be pulled.

        Returns
        -------
        A single arm.

        """
        if self.burn_in and (arm_id := self._arm_in_burn_in(arm_ids)) is not None:
            return arm_id
        return self._pull(arm_ids)

    def update(self, arm_id: ArmID, *reward_args: typing.Any, **reward_kwargs: typing.Any) -> None:
        """Update an arm's state.

        Parameters
        ----------
        arm_id
            The arm to update.
        reward_kwargs
            Keyword arguments to pass to the reward object.

        """
        if self.reward_scaler:
            reward = reward_args[0]
            self.reward_scaler._update(y=reward)
            reward = self.reward_scaler.func(reward)
            reward_args = (reward,)

        typing.cast(_UpdatableReward, self._rewards[arm_id]).update(*reward_args, **reward_kwargs)
        self._counts[arm_id] += 1
        self._n += 1

    @property
    def ranking(self) -> list[ArmID]:
        """Return the list of arms in descending order of performance."""
        return sorted(
            self._rewards,
            key=self._reward_for_arm,
            reverse=True,
        )

    def __repr__(self) -> str:
        ranking = self.ranking
        return utils.pretty.print_table(
            headers=[
                "Arm ID",
                "Reward",
                "Pulls",
                "Share",
            ],
            columns=[
                list(map(str, ranking)),
                [str(self._rewards[arm_id]) for arm_id in ranking],
                [f"{self._counts[arm_id]:,d}" for arm_id in ranking],
                [f"{(self._counts[arm_id] / self._n) if self._n else 0:.2%}" for arm_id in ranking],
            ],
        )


class ContextualPolicy(Policy):
    """Contextual bandit policy base class.

    Parameters
    ----------
    reward_obj
        The reward object used to measure the performance of each arm. This can be a metric, a
        statistic, or a distribution.
    reward_scaler
        A reward scaler used to scale the rewards before they are fed to the reward object. This
        can be useful to scale the rewards to a (0, 1) range for instance.
    burn_in
        The number of steps to use for the burn-in phase. Each arm is given the chance to be pulled
        during the burn-in phase. This is useful to mitigate selection bias.

    """

    @abc.abstractmethod
    def _pull(self, arm_ids: Sequence[ArmID], context: Context | None = None) -> ArmID: ...

    def pull(self, arm_ids: Sequence[ArmID], context: Context | None = None) -> ArmID:
        """Pull arm(s).

        This method is a generator that yields the arm(s) that should be pulled. During the burn-in
        phase, all the arms that have not been pulled enough times are yielded. Once the burn-in
        phase is over, the policy is allowed to choose the arm(s) that should be pulled. If you
        only want to pull one arm at a time during the burn-in phase, simply call
        `next(policy.pull(arms))`.

        Parameters
        ----------
        arm_ids
            The list of arms that can be pulled.
        context
            The context associated with the arm. Doesn't have to be provided if the policy is not
            contextual.

        Returns
        -------
        A single arm.

        """
        if self.burn_in and (arm_id := self._arm_in_burn_in(arm_ids)) is not None:
            return arm_id
        return self._pull(arm_ids, context=context)

    def update(
        self,
        arm_id: ArmID,
        context: Context | None,
        *reward_args: typing.Any,
        **reward_kwargs: typing.Any,
    ) -> None:
        """Update an arm's state.

        Parameters
        ----------
        arm_id
            The arm to update.
        context
            The context associated with the arm. Doesn't have to be provided if the policy is not
            contextual.
        reward_kwargs
            Keyword arguments to pass to the reward object.

        """
        super().update(arm_id, *reward_args, **reward_kwargs)
