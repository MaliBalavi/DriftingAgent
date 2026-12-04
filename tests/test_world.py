from drifting_agent.config import INPUT_COUNT, SimulationConfig
from drifting_agent.geometry import Segment
from drifting_agent.tools.levels import load_level, save_level
from drifting_agent.world import Level, Simulation, clamp


def _tiny_level() -> Level:
    return Level(
        walls=[
            Segment(0, 0, 200, 0),
            Segment(200, 0, 200, 200),
            Segment(200, 200, 0, 200),
            Segment(0, 200, 0, 0),
        ],
        checkpoints=[Segment(50, 0, 50, 50)],
        location=(100, 100, 0.0),
    )


def test_observation_shape_and_range() -> None:
    simulation = Simulation(_tiny_level())
    observation = simulation.observe()
    assert len(observation) == INPUT_COUNT
    assert all(0.0 <= value <= 1.0 for value in observation)


def test_simulation_is_deterministic() -> None:
    action = [True, False, False, False]
    first, second = Simulation(_tiny_level()), Simulation(_tiny_level())
    for _ in range(10):
        a, b = first.step(action), second.step(action)
        assert a.observation == b.observation
        assert a.reward == b.reward


def test_gas_moves_the_car_forward() -> None:
    simulation = Simulation(_tiny_level(), config=SimulationConfig(max_steps=1000))
    before = simulation.car.x
    for _ in range(20):
        simulation.step([True, False, False, False])
    assert simulation.car.x > before
    assert simulation.steps == 20


def test_reset_restores_state() -> None:
    simulation = Simulation(_tiny_level())
    for _ in range(10):
        simulation.step([True, False, False, False])
    simulation.reset()
    assert simulation.car.x == 100.0
    assert simulation.car.vx == 0.0
    assert simulation.steps == 0
    assert simulation.score == 0


def test_level_json_roundtrip(tmp_path) -> None:
    level = _tiny_level()
    level.name = "test track"
    path = save_level(level, tmp_path / "level.json")
    loaded = load_level(path)
    assert loaded.name == "test track"
    assert len(loaded.walls) == len(level.walls)
    assert loaded.location == level.location
    assert loaded.proportions == level.proportions


def test_clamp() -> None:
    assert clamp(-1) == 0.0
    assert clamp(0.5) == 0.5
    assert clamp(2) == 1.0
