"""Central configuration and tunable hyperparameters.

Everything that used to be duplicated across ``const.py`` and a dozen trainer
scripts now lives here.  The limits are used to squeeze every observation into
the ``[0, 1]`` range expected by the neural networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Physical limits (used for observation normalisation)
# ---------------------------------------------------------------------------

MAX_CAR_MASS = 100.0
MAX_CAR_LENGTH = 200.0
MAX_CAR_WIDTH = 100.0
MAX_CAR_FRICTION = 200.0  # `ni` in the original code
MAX_CAR_BRAKE_MULTIPLIER = 120.0  # `k` in the original code
MAX_CAR_PULL = 10_000.0
MAX_CAR_VX = 1_000.0
MAX_CAR_VY = 1_000.0

# Largest ray distance that still carries useful information.  Sensor values
# are divided by this number before being fed to a model.
RAY_RANGE = 2_000.0

# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

RAY_COUNT = 7
PARAM_COUNT = 6  # mass, length, width, friction, brake multiplier, pull
STATE_COUNT = 4  # sin(orientation), cos(orientation), velocity x, velocity y
ACTION_COUNT = 4  # gas, brake, steer left, steer right

INPUT_COUNT = PARAM_COUNT + STATE_COUNT + 2 * RAY_COUNT  # 24

# Indices of the different blocks inside the flat observation vector.
PARAMS_SLICE = slice(0, PARAM_COUNT)
STATES_SLICE = slice(PARAM_COUNT, PARAM_COUNT + STATE_COUNT)
RAYS_SLICE = slice(PARAM_COUNT + STATE_COUNT, INPUT_COUNT)

ACTION_NAMES = ("gas", "brake", "left", "right")

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CarSpec:
    """Immutable description of a car's physical properties."""

    mass: float = 5.0
    length: float = 40.0
    width: float = 20.0
    color: tuple[int, int, int] = (100, 200, 255)
    pull: float = 1_500.0
    friction: float = 10.0
    brake_multiplier: float = 5.0
    location: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def as_legacy_tuple(self) -> tuple:
        """Return the tuple layout used by the original scripts."""
        return (
            self.mass,
            self.length,
            self.width,
            list(self.color),
            self.pull,
            self.friction,
            self.location,
            self.brake_multiplier,
        )

    @classmethod
    def from_legacy_tuple(cls, values: tuple) -> CarSpec:
        return cls(
            mass=values[0],
            length=values[1],
            width=values[2],
            color=tuple(values[3]),
            pull=values[4],
            friction=values[5],
            location=tuple(values[6]),
            brake_multiplier=values[7],
        )


DEFAULT_CAR = CarSpec()


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Options shared by every environment wrapper."""

    ray_count: int = RAY_COUNT
    max_steps: int = 1_500
    ray_range: float = RAY_RANGE
    # How close a wall may get before the reward function starts punishing.
    safety_distance: float = 20.0
    use_quadtree: bool = True


@dataclass(frozen=True, slots=True)
class GAConfig:
    """Hyperparameters for the genetic-algorithm trainer."""

    population_size: int = 100
    generations: int = 10_000
    steps_per_episode: int = 5_000
    mutation_rate: float = 0.1
    mutation_strength: float = 0.2
    elite_fraction: float = 0.2
    action_threshold: float = 0.5
    device: str = "auto"
    seed: int = 42


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """Hyperparameters for the stable-baselines3 PPO trainer."""

    total_timesteps: int = 250_000
    device: str = "auto"
    verbose: int = 1
    max_steps: int = 1_500


@dataclass(frozen=True, slots=True)
class SupervisedConfig:
    """Hyperparameters for imitation (behaviour cloning) training."""

    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    # Keep every non-gas frame but only this fraction of the (very common)
    # gas-only frames.  Set to 1.0 to disable balancing.
    gas_keep_fraction: float = 1.0
    validation_fraction: float = 0.1
    seed: int = 42


# ---------------------------------------------------------------------------
# Default paths, relative to the installed ``clean_igrica.data`` folder.
# ---------------------------------------------------------------------------

DATA_DIR: Path = Path(__file__).resolve().parent / "data"
DEFAULT_LEVEL: Path = DATA_DIR / "levels" / "11.json"
DEFAULT_RECORDINGS_DIR: Path = DATA_DIR / "recordings"
DEFAULT_MODELS_DIR: Path = Path("models")
