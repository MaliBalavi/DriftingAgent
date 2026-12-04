"""Framework adapters around the shared :class:`~clean_igrica.world.Simulation`."""

from .ppo import CarRacingEnv, env_factory

__all__ = ["CarRacingEnv", "env_factory"]
