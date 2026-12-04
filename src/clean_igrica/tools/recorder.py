"""Record human demonstrations for behaviour cloning."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

from ..config import CarSpec, SimulationConfig
from ..tools.levels import load_level, save_recording
from ..world import Simulation


@dataclass(slots=True)
class RecorderConfig:
    level: Path | str
    output_dir: Path = Path("recordings")
    car_spec: CarSpec = CarSpec()
    simulation: SimulationConfig = SimulationConfig()
    max_steps: int = 10_000


class Recorder:
    """Drive with WASD/Space and save every ``(state, action)`` frame."""

    def __init__(self, config: RecorderConfig) -> None:
        self.config = config

    @staticmethod
    def _keyboard_action(keys) -> list[bool]:
        import pygame

        return [
            bool(keys[pygame.K_w]),
            bool(keys[pygame.K_SPACE]),
            bool(keys[pygame.K_a]),
            bool(keys[pygame.K_d]),
        ]

    def run(self) -> Path | None:
        import pygame

        config = self.config
        level = load_level(config.level)
        simulation = Simulation(level, config.car_spec, config.simulation)
        simulation.reset()

        pygame.init()
        screen = pygame.display.set_mode((int(level.proportions[0]), int(level.proportions[1])))
        pygame.display.set_caption("Recorder - W gas, Space brake, A/D steer, Q quit")
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 36)

        records: list[tuple[list[float], list[bool]]] = []
        poses = []
        running = True
        try:
            for _ in range(config.max_steps):
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_q
                    ):
                        running = False
                if not running:
                    break

                action = self._keyboard_action(pygame.key.get_pressed())
                records.append((simulation.observe(), action))
                poses.append(simulation.car.pose())
                result = simulation.step(action)

                simulation.render()
                screen.blit(
                    font.render(f"Frames: {len(records)}", True, (255, 255, 255)), (50, 150)
                )
                pygame.display.flip()
                clock.tick(level.fps)

                if result.terminated or result.truncated:
                    print("Episode finished - saving recording.")
                    break
        finally:
            pygame.quit()

        if not records:
            print("Nothing recorded.")
            return None

        config.output_dir.mkdir(parents=True, exist_ok=True)
        existing = {path.stem for path in config.output_dir.glob("*")}
        number = next(i for i in itertools.count(1) if str(i) not in existing)
        path = save_recording(
            records,
            config.output_dir / f"{number}.json",
            poses=poses,
            level=config.level,
        )
        print(f"Saved {len(records)} frames to {path}")
        return path
