from drifting_agent.agents import DistanceHeuristic
from drifting_agent.config import DATA_DIR, SimulationConfig
from drifting_agent.geometry import Segment
from drifting_agent.tools.levels import load_level
from drifting_agent.world import Level, Simulation


def _simulation() -> Simulation:
    level = load_level(DATA_DIR / "levels" / "11.json")
    simulation = Simulation(level)
    simulation.reset()
    return simulation


def _open_level(*, walls: list[Segment] | None = None) -> Level:
    border = [
        Segment(0, 0, 2000, 0),
        Segment(2000, 0, 2000, 2000),
        Segment(2000, 2000, 0, 2000),
        Segment(0, 2000, 0, 0),
    ]
    return Level(walls=border + list(walls or []), checkpoints=[], location=(1000, 1000, 0.0))


def test_heuristic_action_is_well_formed() -> None:
    action = DistanceHeuristic().act(_simulation())
    assert len(action) == 4
    assert all(isinstance(flag, bool) for flag in action)
    assert action[0] != action[1]  # gas and brake are mutually exclusive


def test_heuristic_brakes_when_moving_towards_a_close_wall() -> None:
    level = _open_level(walls=[Segment(1040, 900, 1040, 1100)])
    simulation = Simulation(level)
    simulation.reset()
    simulation.car.vx = 20.0
    action = DistanceHeuristic(brake_margin=1e9).act(simulation)
    assert action[1] is True


def test_heuristic_does_not_brake_while_stationary() -> None:
    level = _open_level(walls=[Segment(1001, 900, 1001, 1100)])
    simulation = Simulation(level)
    simulation.reset()
    action = DistanceHeuristic(brake_margin=1e9).act(simulation)
    assert action[1] is False
    assert action[0] is True


def test_heuristic_steers_away_from_a_wall() -> None:
    level = _open_level(walls=[Segment(1010, 1000, 1010, 1400)])
    simulation = Simulation(level)
    simulation.reset()
    action = DistanceHeuristic().act(simulation)
    assert action[2] is True
    assert action[3] is False


def test_heuristic_steers_towards_a_checkpoint() -> None:
    level = _open_level()
    level.checkpoints = [Segment(950, 500, 1050, 500)]
    simulation = Simulation(level)
    simulation.reset()
    action = DistanceHeuristic().act(simulation)
    assert action[2] is True  # the gate is to the left (smaller y)
    assert action[3] is False


def test_heuristic_runs_an_episode() -> None:
    level = load_level(DATA_DIR / "levels" / "11.json")
    simulation = Simulation(level, config=SimulationConfig(max_steps=50))
    simulation.reset()
    reward = DistanceHeuristic().run_episode(simulation, max_steps=50)
    assert isinstance(reward, float)
