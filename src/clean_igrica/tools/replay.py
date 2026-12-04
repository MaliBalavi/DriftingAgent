"""Manual driving and recorded-action playback."""

from __future__ import annotations

from pathlib import Path

from ..config import SimulationConfig
from ..tools.levels import load_level, load_recording, load_recording_meta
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
    verify: bool = True,
) -> float:
    """Replay a recording and return the accumulated reward.

    New recordings store the exact car pose and level, so the run is
    reproduced from frame 0.  ``verify`` checks each simulated observation
    against the recorded one and reports the first divergence.
    """
    import pygame

    level, simulation, screen, clock, font = _prepare(level_path, config)
    records = load_recording(recording_path)
    recorded_level, pose = load_recording_meta(recording_path)

    if recorded_level and Path(recorded_level).name != Path(level_path).name:
        print(
            f"Warning: recording was made on '{recorded_level}' but replaying on "
            f"'{level_path}'. Pass --level {recorded_level} to see the original run."
        )
    if pose is None:
        print(
            "Warning: this recording has no stored pose (legacy format); "
            "starting from the level spawn may not reproduce the run."
        )
    else:
        simulation.restore(pose)

    total_reward = 0.0
    divergence: tuple[int, float] | None = None
    print(f"Replaying {len(records)} frames from {recording_path}")

    try:
        for index, (state, action) in enumerate(records):
            if _quit_requested():
                break
            if verify and divergence is None:
                simulated = simulation.observe()
                difference = max(abs(a - b) for a, b in zip(simulated, state, strict=True))
                if difference > 0.01:
                    divergence = (index, difference)
            result = simulation.step(action)
            total_reward += result.reward
            simulation.render()
            screen.blit(
                font.render(f"Reward: {result.reward:+.4f}", True, (255, 255, 255)), (50, 150)
            )
            pygame.display.flip()
            clock.tick(fps)
            if result.terminated or result.truncated:
                print(f"Episode ended at frame {index}.")
                break
    finally:
        pygame.quit()

    if divergence is not None:
        index, difference = divergence
        print(
            f"Warning: replay diverged from the recording at frame {index} "
            f"(max observation difference {difference:.4f})."
        )
    else:
        print("Replay matches the recorded observations.")

    print(f"Replay ended. Total reward: {total_reward:.3f}")
    return total_reward
