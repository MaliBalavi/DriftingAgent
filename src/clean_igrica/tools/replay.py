"""Manual driving and recorded-action playback."""

from __future__ import annotations

from pathlib import Path

from ..config import SimulationConfig
from ..tools.levels import load_level, load_recording
from ..world import Simulation


def _prepare(level_path: Path | str, config: SimulationConfig):
    import pygame

    level = load_level(level_path)
    simulation = Simulation(level, config=config)
    simulation.reset()
    pygame.init()
    screen = pygame.display.set_mode((int(level.proportions[0]), int(level.proportions[1])))
    pygame.display.set_caption("Self-driving car - Q to quit")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 36)
    return level, simulation, screen, clock, font


def _quit_requested() -> bool:
    import pygame

    return any(
        event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q)
        for event in pygame.event.get()
    )


def drive(level_path: Path | str, *, config: SimulationConfig = SimulationConfig()) -> None:
    """Control the car manually with W / Space / A / D."""
    import pygame

    level, simulation, screen, clock, font = _prepare(level_path, config)
    try:
        while not _quit_requested():
            keys = pygame.key.get_pressed()
            action = [
                bool(keys[pygame.K_w]),
                bool(keys[pygame.K_SPACE]),
                bool(keys[pygame.K_a]),
                bool(keys[pygame.K_d]),
            ]
            result = simulation.step(action)
            simulation.render()
            screen.blit(font.render(f"Score: {simulation.score}", True, (255, 255, 255)), (50, 150))
            pygame.display.flip()
            clock.tick(level.fps)
            if result.terminated or result.truncated:
                print("Episode finished - resetting.")
                simulation.reset()
    finally:
        pygame.quit()


def replay(
    level_path: Path | str,
    recording_path: Path | str,
    *,
    config: SimulationConfig = SimulationConfig(),
    fps: int = 30,
) -> float:
    """Replay a recording and return the accumulated reward."""
    import pygame

    level, simulation, screen, clock, font = _prepare(level_path, config)
    records = load_recording(recording_path)
    total_reward = 0.0
    print(f"Replaying {len(records)} frames from {recording_path}")

    try:
        for _, action in records:
            if _quit_requested():
                break
            result = simulation.step(action)
            total_reward += result.reward
            simulation.render()
            screen.blit(
                font.render(f"Reward: {result.reward:+.4f}", True, (255, 255, 255)), (50, 150)
            )
            pygame.display.flip()
            clock.tick(fps)
            if result.terminated or result.truncated:
                print("Episode finished - resetting.")
                simulation.reset()
    finally:
        pygame.quit()

    print(f"Replay ended. Total reward: {total_reward:.3f}")
    return total_reward
