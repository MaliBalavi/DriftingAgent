"""Lightweight 2D geometry used by the simulator.

The original implementation created a ``Line`` object for every ray, then
called ``is_intersecting`` and ``intersection_point`` separately - computing the
same cross products twice.  Here a single intersection routine returns the two
line parameters, which the ray caster reuses to get distances directly (no
square roots, no temporary point objects).  Axis-aligned bounding boxes cull
obviously irrelevant walls before the precise test.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

Point = tuple[float, float]

_EPSILON = 1e-12


@dataclass(slots=True)
class Segment:
    """A line segment between two distinct endpoints."""

    x1: float
    y1: float
    x2: float
    y2: float
    turned: bool = True

    def __post_init__(self) -> None:
        if (self.x1, self.y1) == (self.x2, self.y2):
            raise ValueError("A segment must have two distinct endpoints.")

    # -- basic properties ---------------------------------------------------
    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(min_x, min_y, max_x, max_y)`` bounding box."""
        return (
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )

    @property
    def start(self) -> Point:
        return (self.x1, self.y1)

    @property
    def end(self) -> Point:
        return (self.x2, self.y2)

    # -- intersection -------------------------------------------------------
    def intersection_parameters(self, other: Segment) -> tuple[float, float] | None:
        """Return ``(t, u)`` if the two segments intersect, else ``None``.

        ``t`` is the position along this segment and ``u`` the position along
        *other*; both lie in ``[0, 1]`` for a real intersection.  Parallel and
        degenerate segments never intersect.
        """
        r_x = self.x2 - self.x1
        r_y = self.y2 - self.y1
        s_x = other.x2 - other.x1
        s_y = other.y2 - other.y1

        denominator = r_x * s_y - r_y * s_x
        if abs(denominator) < _EPSILON:
            return None

        q_p_x = other.x1 - self.x1
        q_p_y = other.y1 - self.y1
        t = (q_p_x * s_y - q_p_y * s_x) / denominator
        u = (q_p_x * r_y - q_p_y * r_x) / denominator

        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return t, u
        return None

    def intersects(self, other: Segment) -> bool:
        """Cheap boolean intersection test."""
        return self.intersection_parameters(other) is not None

    def intersection_point(self, other: Segment) -> Point | None:
        """Coordinate of the intersection, or ``None``."""
        params = self.intersection_parameters(other)
        if params is None:
            return None
        t, _ = params
        return (self.x1 + t * (self.x2 - self.x1), self.y1 + t * (self.y2 - self.y1))

    # -- presentation / serialisation --------------------------------------
    def draw(self, surface, color) -> None:  # pragma: no cover - needs pygame
        """Draw the segment when ``turned`` is true (pygame imported lazily)."""
        if self.turned:
            import pygame

            pygame.draw.line(surface, color, (self.x1, self.y1), (self.x2, self.y2))

    def to_dict(self) -> dict:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "turned": self.turned,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Segment:
        return cls(
            x1=data["x1"],
            y1=data["y1"],
            x2=data["x2"],
            y2=data["y2"],
            turned=data.get("turned", True),
        )


def bboxes_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    """Return ``False`` when two bounding boxes are definitely disjoint."""
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def cast_ray(
    origin: Point,
    angle: float,
    max_distance: float,
    segments: Sequence[Segment],
    *,
    skip_unturned: bool = False,
) -> float:
    """Distance to the closest segment along ``angle``, capped at ``max_distance``."""
    x, y = origin
    end_x = x + max_distance * math.cos(angle)
    end_y = y + max_distance * math.sin(angle)
    ray_bounds = (min(x, end_x), min(y, end_y), max(x, end_x), max(y, end_y))

    best = max_distance
    best_sq = best * best

    for segment in segments:
        if skip_unturned and not segment.turned:
            continue
        if not bboxes_overlap(ray_bounds, segment.bounds):
            continue

        # Inline the cross-product math: the ray parameter `t` alone gives the
        # distance, so there is no need to build an intersection point.
        r_x, r_y = end_x - x, end_y - y
        s_x, s_y = segment.x2 - segment.x1, segment.y2 - segment.y1
        denominator = r_x * s_y - r_y * s_x
        if abs(denominator) < _EPSILON:
            continue

        q_p_x, q_p_y = segment.x1 - x, segment.y1 - y
        t = (q_p_x * s_y - q_p_y * s_x) / denominator
        u = (q_p_x * r_y - q_p_y * r_x) / denominator
        if not (0.0 <= t <= 1.0 and 0.0 <= u <= 1.0):
            continue

        distance_sq = (t * max_distance) ** 2
        if distance_sq < best_sq:
            best_sq = distance_sq
            best = t * max_distance

    return best


def cast_rays(
    origin: Point,
    orientation: float,
    count: int,
    segments: Sequence[Segment],
    max_distance: float,
    *,
    field_of_view: float = math.pi,
    skip_unturned: bool = False,
) -> list[float]:
    """Cast ``count`` rays evenly spread over ``field_of_view``.

    By default the fan covers the 180 degrees in front of the car, matching the
    original simulator: ``orientation - pi/2`` to ``orientation + pi/2``.
    """
    if count < 1:
        return []

    step = field_of_view / (count - 1) if count > 1 else 0.0
    start = orientation if count == 1 else orientation - field_of_view / 2.0

    return [
        cast_ray(origin, start + index * step, max_distance, segments, skip_unturned=skip_unturned)
        for index in range(count)
    ]


def rotated_corners(
    x: float, y: float, orientation: float, length: float, width: float
) -> list[Point]:
    """Four corners of a rotated rectangle, in clockwise order."""
    cos_o, sin_o = math.cos(orientation), math.sin(orientation)
    half_length, half_width = length / 2.0, width / 2.0
    local = (
        (-half_length, -half_width),
        (half_length, -half_width),
        (half_length, half_width),
        (-half_length, half_width),
    )
    return [(x + lx * cos_o - ly * sin_o, y + lx * sin_o + ly * cos_o) for lx, ly in local]


def corner_segments(corners: Sequence[Point]) -> list[Segment]:
    """Turn a polygon's corners into its four edge segments."""
    return [Segment(*corners[i], *corners[(i + 1) % len(corners)]) for i in range(len(corners))]


def quadrant_flags(x: float, y: float, width: float, height: float) -> list[bool]:
    """Which quadrant a point falls in: NW, NE, SW, SE."""
    return [
        x < width / 2.0 and y < height / 2.0,
        x >= width / 2.0 and y < height / 2.0,
        x < width / 2.0 and y >= height / 2.0,
        x >= width / 2.0 and y >= height / 2.0,
    ]


def select_by_quadrants(
    segments: Iterable[Segment],
    segment_quadrants: Sequence[Sequence[bool]],
    active_quadrants: Sequence[bool],
) -> list[Segment]:
    """Keep segments that touch at least one of the active quadrants."""
    result: list[Segment] = []
    for segment, flags in zip(segments, segment_quadrants, strict=True):
        if any(flag and active for flag, active in zip(flags, active_quadrants, strict=True)):
            result.append(segment)
    return result
