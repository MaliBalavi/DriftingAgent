from drifting_agent.config import DATA_DIR
from drifting_agent.tools.levels import (
    load_level,
    load_recording,
    load_recording_meta,
    save_recording,
)
from drifting_agent.world import Simulation


def test_recording_stores_pose_and_level(tmp_path) -> None:
    sim = Simulation(load_level(DATA_DIR / "levels" / "11.json"))
    observation = sim.reset()
    frames = [(observation, [True, False, False, False])]
    poses = [sim.car.pose()]
    sim.step(frames[0][1])
    frames.append((sim.observe(), [False, False, True, False]))
    poses.append(sim.car.pose())

    path = save_recording(frames, tmp_path / "run.json", poses=poses, level="levels/11.json")
    assert load_recording(path) == frames
    level, pose = load_recording_meta(path)
    assert level == "levels/11.json"
    assert pose == poses[0]


def test_restored_pose_reproduces_the_run(tmp_path) -> None:
    """Replay from a stored pose must match every recorded observation."""
    level = load_level(DATA_DIR / "levels" / "11.json")
    recording = Simulation(level)
    observation = recording.reset()
    actions = [
        [True, False, False, False],
        [False, False, True, False],
        [True, False, False, False],
    ]
    frames = []
    poses = []
    for action in actions:
        frames.append((observation, action))
        poses.append(recording.car.pose())
        observation = recording.step(action).observation

    path = save_recording(frames, tmp_path / "run.json", poses=poses, level="levels/11.json")

    _, start_pose = load_recording_meta(path)
    playback = Simulation(level)
    playback.restore(start_pose)
    for (expected, action), expected_pose in zip(load_recording(path), poses, strict=True):
        actual = playback.observe()
        assert actual == expected
        assert playback.car.pose() == expected_pose
        playback.step(action)


def test_legacy_recording_has_no_pose(tmp_path) -> None:
    path = DATA_DIR / "legacy" / "recordings" / "1.pkl"
    assert load_recording_meta(path) == (None, None)
