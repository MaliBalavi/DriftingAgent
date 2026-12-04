"""Read data produced by the original project.

The old pickles reference classes from a module named ``ClassesML2``.  Rather
than shipping that module forever, we temporarily register a tiny shim while
unpickling and immediately convert the objects into the clean dataclasses used
by this package.
"""

from __future__ import annotations

import math
import pickle
import sys
import types
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import INPUT_COUNT, PARAM_COUNT, STATE_COUNT
from .geometry import Segment
from .world import Car, Level


class _LegacyLevel:
    """Only exists so ``pickle`` can restore old ``Level.__dict__`` values."""


class _LegacyLine:
    """Plain (non-slotted) stand-in so old pickled lines restore cleanly."""


@contextmanager
def _legacy_module() -> Iterator[None]:
    """Make ``import ClassesML2`` resolve while legacy pickles are loaded."""
    shim = types.ModuleType("ClassesML2")
    shim.Line = _LegacyLine
    shim.Level = _LegacyLevel
    shim.Car = Car
    # Functions occasionally referenced by pickled objects in other projects.
    for name in ("new_ray_intersection", "theVdis", "one_ray_intersection", "send_intersections"):
        setattr(shim, name, lambda *args, **kwargs: None)

    previous = sys.modules.get("ClassesML2")
    sys.modules["ClassesML2"] = shim
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("ClassesML2", None)
        else:
            sys.modules["ClassesML2"] = previous


def _as_segment(value: Any) -> Segment:
    return Segment(
        x1=value.x1,
        y1=value.y1,
        x2=value.x2,
        y2=value.y2,
        turned=getattr(value, "turned", True),
    )


def load_legacy_level(path: Path | str) -> Level:
    """Load an old ``.pkl`` level and convert it into a :class:`Level`."""
    with open(path, "rb") as handle, _legacy_module():
        raw = pickle.load(handle)

    return Level(
        walls=[_as_segment(wall) for wall in raw.walls],
        checkpoints=[_as_segment(gate) for gate in raw.checkpoints],
        background_color=tuple(getattr(raw, "BACKGROUND_COLOR", (0, 0, 0))),
        proportions=tuple(getattr(raw, "proportions", (2_000, 1_200))),
        fps=int(getattr(raw, "FPS", 60)),
        gravity=float(getattr(raw, "g", 9.81)),
        location=tuple(getattr(raw, "location", (100, 100, 0.5 * math.pi))),
        name=Path(path).stem,
    )


def load_legacy_recording(path: Path | str) -> list[tuple[list[float], list[bool]]]:
    """Load an old ``.pkl`` recording of ``(state, action)`` pairs."""
    with open(path, "rb") as handle:
        raw = pickle.load(handle)
    return [(list(state), [bool(value) for value in action]) for state, action in raw]


def migrate_state(state: Sequence[float]) -> list[float]:
    """Convert an old observation into the current normalisation scheme.

    The old code mapped a ray distance ``d`` to ``(d / 2000 + 1) / 2`` which
    mapped a zero distance to ``0.5``.  The current code maps it to
    ``clamp(d / 2000)``, so zero means "wall touching".  Inverting the old
    formula gives ``d = (old * 2 - 1) * 2000`` and therefore ``new = 2*old - 1``.
    Velocities already used the symmetric mapping and are left untouched.
    """
    if len(state) != INPUT_COUNT:
        raise ValueError(f"Expected {INPUT_COUNT} state values, got {len(state)}")
    result = [float(value) for value in state]
    ray_start = PARAM_COUNT + STATE_COUNT
    for index in range(ray_start, INPUT_COUNT):
        result[index] = max(0.0, min(1.0, 2.0 * result[index] - 1.0))
    return result
