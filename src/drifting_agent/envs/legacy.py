"""Compatibility wrapper with the original project's old gym API.

The GA scripts used ``step() -> (state, reward, done, steps, score)``.  New code
should use :class:`~drifting_agent.world.Simulation` directly, but this adapter
keeps any external scripts that expect the old signature working.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..config import INPUT_COUNT, CarSpec, SimulationConfig
from ..world import Level, Simulation

try:  # gym is optional - the wrapper also works without it
    import gym
    from gym import spaces

    _BASE = gym.Env
except ImportError:  # pragma: no cover - depends on environment
    gym = None
    spaces = None
    _BASE = object


class LegacyGymEnv(_BASE):
    """Old-style environment returning five values from ``step``."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        level: Level,
        car_spec: CarSpec = CarSpec(),
        config: SimulationConfig = SimulationConfig(),
    ) -> None:
        if gym is not None:
            super().__init__()
            self.action_space = spaces.MultiBinary(4)
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(INPUT_COUNT,), dtype=np.float32
            )
        self.sim = Simulation(level, car_spec, config)
        self.FPS = level.fps

    def start_pygame(self) -> None:  # pragma: no cover - needs pygame
        import pygame

        pygame.init()
        pygame.display.set_caption("Self-driving car")
        pygame.display.set_mode(
            (int(self.sim.level.proportions[0]), int(self.sim.level.proportions[1]))
        )
        self.clock = pygame.time.Clock()

    def reset(self) -> list[float]:
        return self.sim.reset()

    def step(self, action: Sequence[bool]) -> tuple[list[float], float, bool, int, int]:
        result = self.sim.step(action)
        return (
            result.observation,
            result.reward,
            result.terminated or result.truncated,
            self.sim.steps,
            self.sim.score,
        )

    def render(self) -> None:  # pragma: no cover - needs pygame
        self.sim.render()
        if hasattr(self, "clock"):
            self.clock.tick(self.FPS)
        import pygame

        pygame.display.flip()

    def close(self) -> None:  # pragma: no cover - needs pygame
        import pygame

        pygame.quit()

    @property
    def state(self) -> list[float]:
        return self.sim.observe()

    @state.setter
    def state(self, _: Any) -> None:
        """No-op kept for old scripts that assigned ``env.state``."""
