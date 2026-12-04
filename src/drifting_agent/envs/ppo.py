"""Gymnasium environment used by the stable-baselines3 PPO agent."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..config import (
    INPUT_COUNT,
    CarSpec,
    SimulationConfig,
)
from ..rewards import CalcRewardFunc, RewardScheduler, reward_strategies
from ..tools.levels import load_level
from ..world import Level, Simulation

try:
    import gymnasium as gym

    _BASE = gym.Env
except ImportError:  # pragma: no cover - depends on environment
    gym = None
    _BASE = object


class CarRacingEnv(_BASE):
    """Gymnasium adapter with a staged reward curriculum."""

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        level: Level,
        car_spec: CarSpec = CarSpec(),
        config: SimulationConfig = SimulationConfig(),
        strategies: Sequence[CalcRewardFunc] = reward_strategies,
        curriculum_window: int = 300,
    ) -> None:
        if gym is not None:
            super().__init__()
            self.action_space = gym.spaces.MultiBinary(4)
            self.observation_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(INPUT_COUNT,), dtype=np.float32
            )

        self.level = level
        self.FPS = level.fps
        self.scheduler = RewardScheduler(strategies=tuple(strategies), window=curriculum_window)
        self.sim = Simulation(level, car_spec, config, reward_strategy=self.scheduler.current)

    # -- gymnasium API ------------------------------------------------------
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if gym is not None:
            super().reset(seed=seed, options=options)
        self.scheduler.finish_episode()
        self.sim.reward_strategy = self.scheduler.current
        observation = self.sim.reset(seed=seed)
        return np.asarray(observation, dtype=np.float32), {"strategy": self.scheduler.current_index}

    def step(self, action: Sequence[bool]) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        result = self.sim.step(action)
        self.scheduler.record(result.reward)
        info = dict(result.info)
        info["reward_strategy"] = self.scheduler.current_index
        return (
            np.asarray(result.observation, dtype=np.float32),
            result.reward,
            result.terminated,
            result.truncated,
            info,
        )

    # -- convenience accessors used by the runner/rendering code -----------
    @property
    def car(self):
        return self.sim.car

    @property
    def chosen_walls(self):
        return self.sim.chosen_walls

    @property
    def check_number(self) -> int:
        return self.sim.check_number

    @property
    def score(self) -> int:
        return self.sim.score

    @property
    def steps(self) -> int:
        return self.sim.steps

    def render(self) -> None:  # pragma: no cover - needs pygame
        self.sim.render()

    def close(self) -> None:
        """Nothing to close - rendering is managed by the runner."""


def env_factory(
    level_path: Path | str,
    *,
    car_spec: CarSpec = CarSpec(),
    config: SimulationConfig = SimulationConfig(),
) -> CarRacingEnv:
    """Build a :class:`CarRacingEnv` from a ``.json`` or legacy ``.pkl`` level."""
    return CarRacingEnv(load_level(level_path), car_spec, config)
