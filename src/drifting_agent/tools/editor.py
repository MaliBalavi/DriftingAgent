"""Interactive level editor (walls, spawn point and checkpoints)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..config import DATA_DIR, CarSpec
from ..geometry import Segment
from ..world import Level

Point = tuple[float, float]


@dataclass(slots=True)
class EditorConfig:
    output_dir: Path = DATA_DIR / "levels"
    index: int = 11
    width: int = 2_000
    height: int = 1_200
    fps: int = 60
    gravity: float = 9.81
    snap_distance: float = 15.0


class LevelEditor:
    """Draw a track with the mouse and save it as readable JSON."""

    def __init__(self, config: EditorConfig = EditorConfig()) -> None:
        self.config = config

    @staticmethod
    def _endpoints(segments: Sequence[Segment]) -> list[Point]:
        return [point for segment in segments for point in (segment.start, segment.end)]

    def _snap(self, position: Point, segments: Sequence[Segment]) -> Point:
        threshold = self.config.snap_distance
        for point in self._endpoints(segments):
            if math.hypot(position[0] - point[0], position[1] - point[1]) <= threshold:
                return point
        return position

    def _paint(
        self,
        screen,
        walls: Sequence[Segment],
        checkpoints: Sequence[Segment],
        car: CarSpec | None = None,
        pending: Point | None = None,
        mouse: Point | None = None,
    ) -> None:
        import pygame

        screen.fill((0, 0, 0))
        for segment in walls:
            segment.draw(screen, (255, 255, 255))
        for segment in checkpoints:
            segment.draw(screen, (0, 255, 0))
        if car is not None:
            from ..world import Car

            Car(car).show(screen)
        if pending is not None and mouse is not None:
            pygame.draw.line(screen, (200, 200, 200), pending, mouse)

        pygame.display.flip()

    def _draw_segments(
        self,
        screen,
        title: str,
        kind: str,
        *,
        background_walls: Sequence[Segment] = (),
    ) -> list[Segment]:
        """Collect mouse-click segment pairs until ``Q``/quit."""
        import pygame

        segments: list[Segment] = []
        pending: Point | None = None
        continuous = False
        running = True

        print(f"\n--- {title} ---")
        print("Left click: start/end a segment | N: toggle continuous mode | Q: done")

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise SystemExit(0)
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_n:
                        continuous = not continuous
                    elif event.key == pygame.K_q:
                        running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    end = self._snap(event.pos, segments)
                    if pending is None:
                        pending = end
                    else:
                        if end != pending:
                            segments.append(Segment(*pending, *end))
                        pending = end if continuous else None

            walls = segments if kind == "walls" else background_walls
            gates = segments if kind == "checkpoints" else ()
            self._paint(screen, walls, gates, pending=pending, mouse=pygame.mouse.get_pos())
        return segments

    def _place_car(self, screen, walls: Sequence[Segment]) -> tuple[Point, float]:
        import pygame

        points: list[Point] = []
        print("\n--- Spawn point ---")
        print("Click two points to set the car's position and heading.")
        while len(points) < 2:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise SystemExit(0)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    points.append(tuple(float(v) for v in event.pos))
            self._paint(
                screen,
                walls,
                [],
                pending=points[0] if points else None,
                mouse=pygame.mouse.get_pos(),
            )
        (x, y), (tip_x, tip_y) = points
        return (x, y), math.atan2(tip_y - y, tip_x - x)

    def run(self) -> Path:
        """Run the editor and return the path of the saved level."""
        import pygame

        from .levels import save_level

        config = self.config
        pygame.init()
        screen = pygame.display.set_mode((config.width, config.height))
        pygame.display.set_caption("Level editor")

        try:
            walls = self._draw_segments(screen, "Draw walls", "walls")
            spawn, heading = self._place_car(screen, walls)
            checkpoints = self._draw_segments(
                screen, "Draw checkpoints", "checkpoints", background_walls=walls
            )
        finally:
            pygame.quit()

        car = CarSpec(location=(spawn[0], spawn[1], heading))
        level = Level(
            walls=walls,
            checkpoints=checkpoints,
            proportions=(config.width, config.height),
            fps=config.fps,
            gravity=config.gravity,
            location=car.location,
            name=f"level-{config.index}",
        )
        config.output_dir.mkdir(parents=True, exist_ok=True)
        path = save_level(level, config.output_dir / f"{config.index}.json")
        print(f"Saved level to {path}")
        bundled = DATA_DIR / "levels"
        if path.parent.resolve() != bundled.resolve():
            print(
                f"Note: this level is outside the bundled levels folder ({bundled}). "
                f"Other commands need --level {path} to find it."
            )
        return path
