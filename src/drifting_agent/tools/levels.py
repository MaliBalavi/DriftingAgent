"""Level and recording persistence.

Levels are stored as human-readable JSON.  Legacy ``.pkl`` files are still
accepted everywhere and can be converted permanently with ``migrate``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from ..compat import load_legacy_level, load_legacy_recording, migrate_state
from ..config import DEFAULT_LEVEL
from ..world import CarPose, Level

Record = tuple[list[float], list[bool]]


def load_level(path: Path | str) -> Level:
    """Load a ``.json`` level or convert a legacy ``.pkl`` one on the fly."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Level not found: {path}")
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as handle:
            return Level.from_dict(json.load(handle))
    if path.suffix.lower() == ".pkl":
        return load_legacy_level(path)
    raise ValueError(f"Unsupported level format: {path.suffix} (use .json or .pkl)")


def save_level(level: Level, path: Path | str) -> Path:
    """Write ``level`` as JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(level.to_dict(), handle, indent=2)
    return path


def _frames(raw) -> list[dict]:
    """Accept both the old plain-list format and the new dict format."""
    return raw["frames"] if isinstance(raw, dict) else raw


def load_recording(path: Path | str) -> list[Record]:
    """Load a recording; legacy states are migrated to the current scaling."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Recording not found: {path}")
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)
        return [
            ([float(v) for v in item["state"]], [bool(v) for v in item["action"]])
            for item in _frames(raw)
        ]
    if path.suffix.lower() == ".pkl":
        return [(migrate_state(state), actions) for state, actions in load_legacy_recording(path)]
    raise ValueError(f"Unsupported recording format: {path.suffix}")


def load_recording_meta(path: Path | str) -> tuple[str | None, CarPose | None]:
    """Return the level path and starting car pose stored with a recording.

    Older recordings contain neither; in that case replay must fall back to
    the level spawn, which may not reproduce the original run.
    """
    path = Path(path)
    if path.suffix.lower() != ".json" or not path.exists():
        return None, None
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        return None, None
    pose = None
    for frame in _frames(raw):
        if "pose" in frame:
            pose = CarPose.from_dict(frame["pose"])
            break
    return raw.get("level"), pose


def save_recording(
    records: Iterable[Record],
    path: Path | str,
    *,
    poses: Sequence[CarPose | None] | None = None,
    level: Path | str | None = None,
) -> Path:
    """Store ``(state, action)`` pairs as JSON.

    New recordings also store the full car pose per frame and the level they
    were recorded on, which lets replay reproduce the run exactly.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = list(records)
    pose_list: list[CarPose | None] = list(poses) if poses is not None else [None] * len(items)
    if len(pose_list) != len(items):
        raise ValueError("poses must have the same length as records")

    frames = []
    for (state, action), pose in zip(items, pose_list, strict=True):
        frame = {
            "state": [float(v) for v in state],
            "action": [bool(v) for v in action],
        }
        if pose is not None:
            frame["pose"] = pose.to_dict()
        frames.append(frame)

    payload = {
        "format": "drifting-agent-recording/2",
        "level": str(level) if level is not None else None,
        "frames": frames,
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def resolve_levels(
    paths: Sequence[Path | str],
    *,
    recursive: bool = False,
) -> list[Path]:
    """Expand files/directories into a list of playable level paths."""
    resolved: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = sorted(path.rglob("*") if recursive else path.iterdir())
            chosen = [item for item in candidates if item.suffix.lower() in {".json", ".pkl"}]
        elif path.exists():
            chosen = [path]
        else:
            raise FileNotFoundError(f"Level not found: {path}")
        for candidate in chosen:
            if candidate not in resolved:
                resolved.append(candidate)
    if not resolved:
        raise ValueError("No levels were found.")
    return resolved


def migrate_legacy_levels(source: Path | str, destination: Path | str) -> list[Path]:
    """Convert every ``.pkl`` level in ``source`` into JSON in ``destination``."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for path in sorted(source.glob("*.pkl")):
        target = destination / f"{path.stem}.json"
        save_level(load_legacy_level(path), target)
        written.append(target)
    return written


def migrate_legacy_recordings(source: Path | str, destination: Path | str) -> list[Path]:
    """Convert every ``.pkl`` recording in ``source`` into JSON."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for path in sorted(source.glob("*.pkl")):
        target = destination / f"{path.stem}.json"
        save_recording(load_recording(path), target)
        written.append(target)
    return written


def collect_recordings(directory: Path | str) -> list[Record]:
    """Load and concatenate all recordings in a directory."""
    directory = Path(directory)
    records: list[Record] = []
    for path in sorted(directory.glob("*.json")) + sorted(directory.glob("*.pkl")):
        records.extend(load_recording(path))
    return records


def describe_level(level: Level) -> str:
    return (
        f"{level.name}: {len(level.walls)} walls, {len(level.checkpoints)} checkpoints, "
        f"{int(level.proportions[0])}x{int(level.proportions[1])} @ {level.fps} FPS"
    )


def describe_recording(records: Sequence[Record]) -> str:
    counts = [sum(bool(action[i]) for _, action in records) for i in range(4)]
    return f"{len(records)} frames (gas/brake/left/right = {counts})"


__all__ = [
    "DEFAULT_LEVEL",
    "load_level",
    "save_level",
    "load_recording",
    "load_recording_meta",
    "save_recording",
    "resolve_levels",
    "collect_recordings",
    "migrate_legacy_levels",
    "migrate_legacy_recordings",
    "describe_level",
    "describe_recording",
]
