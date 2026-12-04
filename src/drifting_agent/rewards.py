"""Reward functions and the staged reward curriculum.

All rewards are small because PPO/GA both work better when per-step returns
stay near zero.  Each stage adds pressure for speed and checkpoint progress
while discouraging contact with walls.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

SCALE = 0.005


@dataclass(frozen=True, slots=True)
class CalcRewardOpts:
    """Measurements collected during one simulation frame."""

    min_wall_distance: float
    velocity_scalar: float
    crashed: bool
    checkpoint_activated: bool


CalcRewardFunc = Callable[[CalcRewardOpts], float]


def calc_reward_stage_0(opts: CalcRewardOpts) -> float:
    """Warm-up: gentle motion reward, light wall penalty, solid gate bonus."""
    reward = 0.0
    if opts.min_wall_distance < 20.0:
        reward -= (20.0 - opts.min_wall_distance) * 0.2
    reward += opts.velocity_scalar * 0.5
    if opts.checkpoint_activated:
        reward += 10.0
    return reward * SCALE


def calc_reward_stage_1(opts: CalcRewardOpts) -> float:
    """Balanced stage: fast driving, a sharp wall penalty and a strong gate bonus."""
    reward = 0.0
    reward += opts.velocity_scalar * 0.2
    if opts.min_wall_distance < 25.0:
        reward -= (25.0 - opts.min_wall_distance) * 1.5
    if opts.checkpoint_activated:
        reward += 50.0
    if opts.crashed:
        reward -= 10.0
    return reward * SCALE


def calc_reward_stage_2(opts: CalcRewardOpts) -> float:
    """Fine-tuning stage: strong speed bonus, heavy crash fine, huge gate bonus."""
    reward = 0.0
    safe_distance = 20.0
    if opts.min_wall_distance < safe_distance:
        reward -= (safe_distance - opts.min_wall_distance) * 2.0
    reward += opts.velocity_scalar * (4.0 if opts.min_wall_distance >= safe_distance else 1.0)
    if opts.checkpoint_activated:
        reward += 250.0
    if opts.crashed:
        reward -= 50.0
    return reward * SCALE


reward_strategies: tuple[CalcRewardFunc, ...] = (
    calc_reward_stage_0,
    calc_reward_stage_1,
    calc_reward_stage_2,
)


@dataclass
class RewardScheduler:
    """Advance through the reward stages when learning plateaus.

    The PPO environment used to keep this bookkeeping inline in ``step()``.
    Keeping it here makes the behaviour testable and reusable.
    """

    strategies: Sequence[CalcRewardFunc] = reward_strategies
    window: int = 300
    current_index: int = 0
    run_reward_history: list[float] = field(default_factory=list)
    average_reward_history: list[float] = field(default_factory=list)

    @property
    def current(self) -> CalcRewardFunc:
        return self.strategies[self.current_index]

    def record(self, reward: float) -> None:
        self.run_reward_history.append(reward)

    def finish_episode(self) -> None:
        """Called by ``reset``: store the episode average, maybe switch stage."""
        if self.run_reward_history:
            self.average_reward_history.append(
                sum(self.run_reward_history) / len(self.run_reward_history)
            )
        self.run_reward_history.clear()
        if len(self.strategies) > 1 and self._plateaued():
            self.current_index = (self.current_index + 1) % len(self.strategies)

    def _plateaued(self) -> bool:
        window = self.window
        history = self.average_reward_history
        if len(history) < 3 * window:
            return False

        old = history[-3 * window : -2 * window]
        mid = history[-2 * window : -window]
        recent = history[-window:]

        mean_old = statistics.mean(old)
        mean_mid = statistics.mean(mid)
        mean_recent = statistics.mean(recent)
        delta_1 = mean_mid - mean_old
        delta_2 = mean_recent - mean_mid

        small_change = abs(delta_2) < 0.001 * abs(mean_mid)
        negative_trend = delta_2 < -0.001 * abs(mean_mid)
        try:
            std_recent = statistics.stdev(recent)
        except statistics.StatisticsError:
            std_recent = 0.0
        flat_curve = std_recent < 0.01 * abs(mean_recent)

        # ``delta_1`` is intentionally computed: a plateau is only meaningful
        # after an earlier period of improvement.
        return (negative_trend or (small_change and flat_curve)) and delta_1 >= 0.0
