"""A pure-math driving agent: wall-clearance based control.

No learning, no network, no sampling - the action is computed directly from
geometry.  Every frame the controller:

* measures the distance to the closest wall along the current motion direction
  and brakes when that distance drops below a speed-dependent stopping margin;
* scores the three possible headings (steer left / straight / steer right) by
  blending the free distance ahead with the direction of the active checkpoint
  gate, then steers towards the best one.

This is the fourth agent family of the project: the learned policies (GA, PPO,
imitation) fit networks, while this one simply does the maths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from ..config import DEFAULT_CAR, SimulationConfig
from ..geometry import cast_ray, cast_rays
from ..tools.levels import load_level
from ..world import STEER_RATE, CarSpec, Simulation


@dataclass(frozen=True)
class HeuristicConfig:
    """Tuning knobs for the pure-math controller."""

    brake_margin: float = 40.0  # base distance (px) before the car brakes
    brake_speed_gain: float = 2.0  # extra braking distance per px/frame of speed
    lookahead: float = 120.0  # clearance beyond this (px) is equally good
    wall_weight: float = 1.0  # importance of free distance when steering
    goal_weight: float = 1.0  # importance of pointing at the next checkpoint


def _quit_requested(pygame) -> bool:  # noqa: ANN001 - pygame module
    """True when the player asks for a quit (window close or Q key)."""
    return any(
        event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q)
        for event in pygame.event.get()
    )


class DistanceHeuristic:
    """Pure-math controller that acts on wall distance and checkpoint heading."""

    def __init__(
        self,
        *,
        brake_margin: float = HeuristicConfig().brake_margin,
        brake_speed_gain: float = HeuristicConfig().brake_speed_gain,
        lookahead: float = HeuristicConfig().lookahead,
        wall_weight: float = HeuristicConfig().wall_weight,
        goal_weight: float = HeuristicConfig().goal_weight,
        car_spec: CarSpec = DEFAULT_CAR,
        config: SimulationConfig = SimulationConfig(),
    ) -> None:
        self.brake_margin = brake_margin
        self.brake_speed_gain = brake_speed_gain
        self.lookahead = lookahead
        self.wall_weight = wall_weight
        self.goal_weight = goal_weight
        self.car_spec = car_spec
        self.config = config

    # -- sensing ------------------------------------------------------------
    def _walls(self, simulation: Simulation):
        return simulation.chosen_walls if simulation.chosen_walls else simulation.level.walls

    def clearance(self, simulation: Simulation) -> float:
        """Distance to the closest wall in the car's forward fan."""
        car = simulation.car
        distances = cast_rays(
            (car.x, car.y),
            car.ori,
            self.config.ray_count,
            self._walls(simulation),
            self.config.ray_range,
        )
        return min(distances)

    def _heading_clearance(self, simulation: Simulation, heading: float) -> float:
        car = simulation.car
        return cast_ray(
            (car.x, car.y),
            heading,
            self.config.ray_range,
            self._walls(simulation),
        )

    def _goal_heading(self, simulation: Simulation) -> float | None:
        checkpoints = simulation.level.checkpoints
        if not checkpoints:
            return None
        gate = checkpoints[simulation.check_number % len(checkpoints)]
        target = (0.5 * (gate.x1 + gate.x2), 0.5 * (gate.y1 + gate.y2))
        return math.atan2(target[1] - simulation.car.y, target[0] - simulation.car.x)

    # -- acting -------------------------------------------------------------
    def _score(self, simulation: Simulation, heading: float, goal: float | None) -> float:
        clearance = min(self._heading_clearance(simulation, heading), self.lookahead)
        score = self.wall_weight * clearance / self.lookahead
        if goal is not None:
            score += self.goal_weight * (math.cos(heading - goal) + 1.0) / 2.0
        return score

    def act(self, simulation: Simulation) -> list[bool]:
        """Return ``[gas, brake, left, right]`` for the current simulation state."""
        car = simulation.car
        speed = math.hypot(car.vx, car.vy)
        motion = math.atan2(car.vy, car.vx) if speed > 1e-9 else car.ori
        stopping = self.brake_margin + speed * self.brake_speed_gain
        brake = speed > 1.0 and self._heading_clearance(simulation, motion) < stopping

        goal = self._goal_heading(simulation)
        headings = (car.ori - STEER_RATE, car.ori, car.ori + STEER_RATE)
        scores = [self._score(simulation, heading, goal) for heading in headings]
        best = max(range(len(headings)), key=lambda index: scores[index])

        return [not brake, brake, best == 0, best == 2]

    # -- episodes -----------------------------------------------------------
    def run_episode(self, simulation: Simulation, *, max_steps: int = 1_500) -> float:
        """Play one episode with the pure-math policy; return its total reward."""
        total_reward = 0.0
        for _ in range(max_steps):
            action = self.act(simulation)
            result = simulation.step(action)
            total_reward += result.reward
            if result.terminated or result.truncated:
                break
        return total_reward


def run(
    level_path: Path | str,
    *,
    episodes: int = 1,
    max_steps: int = 1_500,
    brake_margin: float = HeuristicConfig().brake_margin,
    brake_speed_gain: float = HeuristicConfig().brake_speed_gain,
    lookahead: float = HeuristicConfig().lookahead,
    wall_weight: float = HeuristicConfig().wall_weight,
    goal_weight: float = HeuristicConfig().goal_weight,
    device: str = "auto",
    visualize: bool = True,
    seed: int | None = None,
) -> float:
    """Run the pure-math heuristic on ``level_path``; return the mean reward."""
    import pygame

    from ..config import SimulationConfig

    level = load_level(level_path)
    simulation_config = SimulationConfig(max_steps=max_steps)
    controller = DistanceHeuristic(
        brake_margin=brake_margin,
        brake_speed_gain=brake_speed_gain,
        lookahead=lookahead,
        wall_weight=wall_weight,
        goal_weight=goal_weight,
        config=simulation_config,
    )

    if visualize:
        pygame.init()
        screen = pygame.display.set_mode((int(level.proportions[0]), int(level.proportions[1])))
        pygame.display.set_caption("Heuristic driver - Q to quit")
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 36)

    rewards: list[float] = []
    try:
        for _ in range(episodes):
            simulation = Simulation(level, config=simulation_config)
            simulation.reset(seed=seed)
            total_reward = 0.0
            for _ in range(max_steps):
                if visualize and _quit_requested(pygame):
                    break
                result = simulation.step(controller.act(simulation))
                total_reward += result.reward
                if visualize:
                    simulation.render()
                    screen.blit(
                        font.render(f"Reward: {result.reward:+.4f}", True, (255, 255, 255)),
                        (50, 150),
                    )
                    pygame.display.flip()
                    clock.tick(level.fps)
                if result.terminated or result.truncated:
                    break
            rewards.append(total_reward)
    finally:
        if visualize:
            pygame.quit()

    mean_reward = sum(rewards) / len(rewards)
    print(f"Heuristic: mean reward {mean_reward:.3f} over {len(rewards)} episode(s)")
    return mean_reward
