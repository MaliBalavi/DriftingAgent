from drifting_agent.compat import migrate_state
from drifting_agent.config import DATA_DIR, INPUT_COUNT
from drifting_agent.tools.levels import (
    describe_level,
    describe_recording,
    load_level,
    load_recording,
)


def test_legacy_level_pickle_is_converted() -> None:
    level = load_level(DATA_DIR / "legacy" / "levels" / "10.pkl")
    assert level.name == "10"
    assert len(level.walls) == 39
    assert len(level.checkpoints) == 16
    assert "walls" in describe_level(level)


def test_legacy_recording_is_migrated() -> None:
    records = load_recording(DATA_DIR / "legacy" / "recordings" / "2.pkl")
    assert len(records) == 804
    state, action = records[0]
    assert len(state) == INPUT_COUNT
    assert len(action) == 4
    assert all(0.0 <= value <= 1.0 for value in state)
    assert "frames" in describe_recording(records)


def test_migrate_state_inverts_old_ray_scaling() -> None:
    state = [0.0] * INPUT_COUNT
    state[0] = 0.5
    state[10] = 0.75  # old mapping => distance 1000 => new 0.5
    migrated = migrate_state(state)
    assert migrated[0] == 0.5
    assert migrated[10] == 0.5
