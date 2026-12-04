"""World model: track, car physics and the simulation loop.

This module is deliberately free of third-party dependencies (not even numpy)
so the core can be imported and tested anywhere.  Rendering imports pygame
lazily, and the RL frameworks live in :mod:`drifting_agent.envs`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .config import (
    DEFAULT_CAR,
    INPUT_COUNT,
    MAX_CAR_BRAKE_MULTIPLIER,
    MAX_CAR_FRICTION,
    MAX_CAR_LENGTH,
    MAX_CAR_MASS,
    MAX_CAR_PULL,
    MAX_CAR_VX,
    MAX_CAR_VY,
    MAX_CAR_WIDTH,
    CarSpec,
    SimulationConfig,
)
from .geometry import (
    Segment,
    cast_rays,
    corner_segments,
    quadrant_flags,
    rotated_corners,
    select_by_quadrants,
)
from .rewards import CalcRewardFunc, CalcRewardOpts, calc_reward_stage_1

STEER_RATE = 0.05  # radians per frame, as in the original game


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    return max(low, min(high, value))


@dataclass
class Level:
    """A race track made of wall segments and checkpoint gates."""

    walls: list[Segment]
    checkpoints: list[Segment]
    background_color: tuple[int, int, int] = (0, 0, 0)
    proportions: tuple[float, float] = (2_000.0, 1_200.0)
    fps: int = 60
    gravity: float = 9.81
    location: tuple[float, float, float] = (100.0, 100.0, 0.5 * math.pi)
    name: str = "unnamed"

    # -- legacy attribute names --------------------------------------------
    @property
    def FPS(self) -> int:
        return self.fps

    @property
    def g(self) -> float:
        return self.gravity

    @property
    def BACKGROUND_COLOR(self) -> tuple[int, int, int]:
        return self.background_color

    @property
    def boolean_walls(self) -> list[list[bool]]:
        """Quad membership of every wall (NW, NE, SW, SE)."""
        width, height = self.proportions
        return [
            [
                any(quadrant_flags(x, y, width, height)[q] for x, y in (wall.start, wall.end))
                for q in range(4)
            ]
            for wall in self.walls
        ]

    # -- rendering ----------------------------------------------------------
    def draw(
        self,
        surface,
        *,
        walls: Sequence[Segment] | None = None,
        active_checkpoint: Segment | None = None,
    ) -> None:  # pragma: no cover - needs pygame
        """Draw the track; ``walls`` can be a pre-filtered subset."""

        surface.fill(self.background_color)
        for wall in self.walls if walls is None else walls:
            wall.draw(surface, (0, 255, 255))
        if active_checkpoint is not None:
            active_checkpoint.draw(surface, (100, 0, 100))

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "drifting-agent-level/1",
            "name": self.name,
            "walls": [wall.to_dict() for wall in self.walls],
            "checkpoints": [checkpoint.to_dict() for checkpoint in self.checkpoints],
            "background_color": list(self.background_color),
            "proportions": list(self.proportions),
            "fps": self.fps,
            "gravity": self.gravity,
            "location": list(self.location),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Level:
        return cls(
            walls=[Segment.from_dict(item) for item in data["walls"]],
            checkpoints=[Segment.from_dict(item) for item in data["checkpoints"]],
            background_color=tuple(data.get("background_color", (0, 0, 0))),
            proportions=tuple(data.get("proportions", (2_000, 1_200))),
            fps=int(data.get("fps", 60)),
            gravity=float(data.get("gravity", 9.81)),
            location=tuple(data.get("location", (100, 100, 0.5 * math.pi))),
            name=data.get("name", "unnamed"),
        )


@dataclass(frozen=True, slots=True)
class CarPose:
    """Complete instantaneous car state, enough to resume a replay exactly."""

    x: float
    y: float
    ori: float
    vx: float
    vy: float
    friction: float

    def to_dict(self) -> dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "ori": self.ori,
            "vx": self.vx,
            "vy": self.vy,
            "friction": self.friction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> CarPose:
        return cls(**{field: float(data[field]) for field in cls.__dataclass_fields__})


@dataclass
class Car:
    """A car with simple thrust / friction physics."""

    spec: CarSpec = field(default_factory=lambda: DEFAULT_CAR)
    x: float = 0.0
    y: float = 0.0
    ori: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    rfx: float = 0.0
    rfy: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    friction: float = 0.0
    base_friction: float = 0.0

    def __post_init__(self) -> None:
        self.friction = self.spec.friction
        self.base_friction = self.spec.friction
        self.reset(self.spec.location)

    def reset(self, location: Sequence[float] | None = None) -> None:
        """Place the car at ``location`` with zero velocity."""
        x, y, ori = location if location is not None else self.spec.location
        self.x, self.y, self.ori = float(x), float(y), float(ori)
        self.vx = self.vy = 0.0
        self.rfx = self.rfy = 0.0
        self.ax = self.ay = 0.0
        self.friction = self.base_friction

    def pose(self) -> CarPose:
        """Snapshot the full physical state (for faithful replays)."""
        return CarPose(
            x=self.x,
            y=self.y,
            ori=self.ori,
            vx=self.vx,
            vy=self.vy,
            friction=self.friction,
        )

    def restore(self, pose: CarPose) -> None:
        """Restore a previously snapshotted physical state."""
        self.x, self.y, self.ori = pose.x, pose.y, pose.ori
        self.vx, self.vy = pose.vx, pose.vy
        self.friction = pose.friction
        self.rfx = self.rfy = 0.0
        self.ax = self.ay = 0.0

    # -- controls -----------------------------------------------------------
    def apply_actions(self, actions: Sequence[bool]) -> None:
        """Apply ``[gas, brake, left, right]`` for one frame."""
        if len(actions) != 4:
            raise ValueError(f"Expected 4 actions, got {len(actions)}")

        self.rfx = self.rfy = 0.0
        self.friction = self.base_friction

        if actions[0]:  # gas
            self.rfx += self.spec.pull * math.cos(self.ori)
            self.rfy += self.spec.pull * math.sin(self.ori)
        if actions[1]:  # brake
            self.friction = self.spec.brake_multiplier * self.base_friction
        if actions[2]:  # steer left
            self.ori -= STEER_RATE
        if actions[3]:  # steer right
            self.ori += STEER_RATE

    def advance(self, fps: int, gravity: float) -> None:
        """Integrate one physics frame."""
        self.ori %= 2.0 * math.pi

        speed = math.hypot(self.vx, self.vy)
        if speed > 0.0:
            self.rfx -= self.spec.mass * gravity * self.friction * (self.vx / speed)
            self.rfy -= self.spec.mass * gravity * self.friction * (self.vy / speed)

        self.ax = (self.rfx / self.spec.mass) / fps
        self.ay = (self.rfy / self.spec.mass) / fps
        self.vx += self.ax
        self.vy += self.ay
        self.x += self.vx / fps
        self.y += self.vy / fps

    # -- collision ----------------------------------------------------------
    def edges(self) -> list[Segment]:
        return corner_segments(
            rotated_corners(self.x, self.y, self.ori, self.spec.length, self.spec.width)
        )

    def intersects(self, segments: Sequence[Segment]) -> bool:
        """True when any car edge crosses any of ``segments``."""
        car_edges = self.edges()
        for car_edge in car_edges:
            for segment in segments:
                if car_edge.intersects(segment):
                    return True
        return False

    def corner_points(self) -> list[tuple[float, float]]:
        return rotated_corners(self.x, self.y, self.ori, self.spec.length, self.spec.width)

    def show(self, surface) -> None:  # pragma: no cover - needs pygame
        """Draw the car and a triangle marking its front."""
        import pygame

        corners = self.corner_points()
        pygame.draw.polygon(surface, self.spec.color, corners)

        half_length = self.spec.width / 2.0
        half_width = self.spec.length / 2.0
        cos_o, sin_o = math.cos(self.ori), math.sin(self.ori)
        front_x = self.x + half_length * cos_o
        front_y = self.y + half_length * sin_o
        triangle = [
            (front_x + half_width * 0.5 * sin_o, front_y - half_width * 0.5 * cos_o),
            (front_x - half_width * 0.5 * sin_o, front_y + half_width * 0.5 * cos_o),
            (front_x + half_length * 0.5 * cos_o, front_y + half_length * 0.5 * sin_o),
        ]
        pygame.draw.polygon(surface, (255, 0, 0), triangle)


@dataclass
class StepResult:
    """Outcome of a single simulation frame."""

    observation: list[float]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class Simulation:
    """One deterministic car-on-a-track simulation.

    A single instance drives all training approaches: the genetic algorithm,
    the gymnasium/PPO wrapper, imitation learning and the manual tools.
    """

    def __init__(
        self,
        level: Level,
        car_spec: CarSpec = DEFAULT_CAR,
        config: SimulationConfig = SimulationConfig(),
        reward_strategy: CalcRewardFunc = calc_reward_stage_1,
    ) -> None:
        self.level = level
        self.config = config
        self.car = Car(car_spec)
        self.reward_strategy = reward_strategy
        self.reset()

    # -- state --------------------------------------------------------------
    def reset(self, seed: int | None = None) -> list[float]:
        """Restart the episode at the level's spawn point."""
        if seed is not None:
            import random

            random.seed(seed)
        self.car.reset(self.level.location)
        self.check_number = 0
        self.steps = 0
        self.score = 0
        self.running = True
        self.chosen_walls: list[Segment] = list(self.level.walls)
        return self._observation(self._sense()[0])

    def restore(self, pose: CarPose) -> list[float]:
        """Resume from an exact recorded pose instead of the level spawn."""
        self.car.restore(pose)
        self.check_number = 0
        self.steps = 0
        self.score = 0
        self.running = True
        self.chosen_walls = list(self.level.walls)
        return self._observation(self._sense()[0])

    def _sense(self) -> tuple[list[float], list[float]]:
        """Return ``(normalised_distances, raw_distances)`` for both sensor fans."""
        origin = (self.car.x, self.car.y)
        walls = self.level.walls
        front = cast_rays(origin, self.car.ori, self.config.ray_count, walls, self.config.ray_range)
        motion_direction = math.atan2(self.car.vy, self.car.vx)
        motion = cast_rays(
            origin, motion_direction, self.config.ray_count, walls, self.config.ray_range
        )
        raw = front + motion
        normalised = [clamp(distance / self.config.ray_range) for distance in raw]
        return normalised, raw

    def _observation(self, normalised_rays: Sequence[float]) -> list[float]:
        """Build the flat, ``[0, 1]`` observation vector."""
        spec = self.car.spec
        observation = [
            clamp(spec.mass / MAX_CAR_MASS),
            clamp(spec.length / MAX_CAR_LENGTH),
            clamp(spec.width / MAX_CAR_WIDTH),
            clamp(self.car.friction / MAX_CAR_FRICTION),
            clamp(spec.brake_multiplier / MAX_CAR_BRAKE_MULTIPLIER),
            clamp(spec.pull / MAX_CAR_PULL),
            (math.sin(self.car.ori) + 1.0) / 2.0,
            (math.cos(self.car.ori) + 1.0) / 2.0,
            (self.car.vx / MAX_CAR_VX + 1.0) / 2.0,
            (self.car.vy / MAX_CAR_VY + 1.0) / 2.0,
            *normalised_rays,
        ]
        assert len(observation) == INPUT_COUNT
        return observation

    def observe(self) -> list[float]:
        """Current observation (useful for recording demonstrations)."""
        return self._observation(self._sense()[0])

    # -- stepping -----------------------------------------------------------
    def step(self, actions: Sequence[bool]) -> StepResult:
        """Apply actions, advance physics and return the new state."""
        self.car.apply_actions(actions)
        self.car.advance(self.level.fps, self.level.gravity)

        if self.config.use_quadtree:
            active_quadrants = quadrant_flags(
                self.car.x, self.car.y, self.level.proportions[0], self.level.proportions[1]
            )
            # The car body can straddle a quadrant boundary, so expand the set
            # with every quadrant touched by its corners.
            for x, y in self.car.corner_points():
                for index, flag in enumerate(quadrant_flags(x, y, *self.level.proportions)):
                    if flag:
                        active_quadrants[index] = True
            self.chosen_walls = select_by_quadrants(
                self.level.walls, self.level.boolean_walls, active_quadrants
            )
        else:
            self.chosen_walls = list(self.level.walls)

        normalised_rays, raw_rays = self._sense()
        min_wall_distance = min(raw_rays)
        velocity_scalar = math.hypot(self.car.vx, self.car.vy)

        crashed = self.car.intersects(self.chosen_walls)
        if crashed:
            self.running = False

        checkpoint_activated = False
        gate = self.level.checkpoints[self.check_number]
        if gate.turned and self.car.intersects([gate]):
            checkpoint_activated = True
            self.score += 1
            self.check_number = (
                (self.check_number + 1) % len(self.level.checkpoints)
                if self.level.checkpoints
                else 0
            )

        reward = self.reward_strategy(
            CalcRewardOpts(
                min_wall_distance=min_wall_distance,
                velocity_scalar=velocity_scalar,
                crashed=crashed,
                checkpoint_activated=checkpoint_activated,
            )
        )

        self.steps += 1
        truncated = self.config.max_steps > 0 and self.steps >= self.config.max_steps
        info = {
            "score": self.score,
            "steps": self.steps,
            "checkpoint": self.check_number,
            "velocity": velocity_scalar,
            "min_wall_distance": min_wall_distance,
            "crashed": crashed,
            "checkpoint_activated": checkpoint_activated,
        }
        return StepResult(
            observation=self._observation(normalised_rays),
            reward=reward,
            terminated=crashed,
            truncated=truncated,
            info=info,
        )

    # -- presentation -------------------------------------------------------
    def render(self, *, show_rays: bool = False) -> None:  # pragma: no cover
        """Render one frame into the pygame display created by the caller."""
        import pygame

        surface = pygame.display.get_surface()
        if surface is None:
            raise RuntimeError("Initialise a pygame display before calling render().")
        gate = self.level.checkpoints[self.check_number] if self.level.checkpoints else None
        self.level.draw(surface, walls=self.chosen_walls, active_checkpoint=gate)
        self.car.show(surface)

        if show_rays:
            origin = (self.car.x, self.car.y)
            count = self.config.ray_count
            step = math.pi / (count - 1) if count > 1 else 0.0
            start = self.car.ori if count == 1 else self.car.ori - math.pi / 2
            for angle, distance in zip(
                [start + i * step for i in range(count)],
                self._sense()[1][: self.config.ray_count],
                strict=True,
            ):
                pygame.draw.line(
                    surface,
                    (120, 120, 120),
                    origin,
                    (
                        self.car.x + distance * math.cos(angle),
                        self.car.y + distance * math.sin(angle),
                    ),
                    1,
                )

        font = pygame.font.Font(None, 36)
        surface.blit(font.render(f"Score: {self.score}", True, (255, 255, 255)), (50, 50))
        surface.blit(font.render(f"Steps: {self.steps}", True, (255, 255, 255)), (50, 100))
