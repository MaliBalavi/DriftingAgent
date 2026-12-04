"""Evaluate a trained agent on one or more levels."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..tools.levels import resolve_levels


def evaluate(
    *,
    agent: str,
    model_path: Path | str | None = None,
    level_paths: Sequence[Path | str],
    episodes: int = 1,
    max_steps: int = 1_500,
    threshold: float = 0.5,
    device: str = "auto",
) -> list[dict]:
    """Run ``agent`` (``ga``, ``ppo`` or ``heuristic``) on each level."""
    if agent != "heuristic" and model_path is None:
        raise ValueError(f"The {agent} agent needs a model path.")
    from stable_baselines3 import PPO

    from ..training.ga import run_model

    results: list[dict] = []

    for path in resolve_levels(list(level_paths), recursive=True):
        if agent == "ga":
            mean_reward, per_level = run_model(
                model_path=model_path,
                level_path=path,
                max_steps=max_steps,
                threshold=threshold,
                device=device,
                visualize=False,
                episodes=episodes,
            )
            for entry in per_level:
                results.append(
                    {
                        "agent": "ga",
                        "model": str(model_path),
                        "level": str(entry["level"]),
                        "reward": entry["reward"],
                        "score": entry["score"],
                        "steps": entry["steps"],
                    }
                )
        elif agent == "ppo":
            from ..envs.ppo import env_factory
            from ..training.ppo import resolve_device

            model = PPO.load(Path(model_path), env=env_factory(path), device=resolve_device(device))
            total_reward = 0.0
            score = 0
            steps = 0
            for _ in range(episodes):
                env = env_factory(path)
                observation, _ = env.reset()
                episode_reward = 0.0
                terminated = truncated = False
                for _ in range(max_steps):
                    action, _ = model.predict(observation, deterministic=True)
                    observation, reward, terminated, truncated, info = env.step(action)
                    episode_reward += float(reward)
                    steps += 1
                total_reward += episode_reward
                score += env.score
            results.append(
                {
                    "agent": "ppo",
                    "model": str(model_path),
                    "level": str(path),
                    "reward": episode_reward if episodes else 0.0,
                    "score": score,
                    "steps": steps,
                }
            )
        elif agent == "heuristic":
            from ..agents import DistanceHeuristic
            from ..config import SimulationConfig
            from ..tools.levels import load_level
            from ..world import Simulation

            controller = DistanceHeuristic()
            for _ in range(episodes):
                simulation = Simulation(
                    load_level(path), config=SimulationConfig(max_steps=max_steps)
                )
                simulation.reset()
                episode_reward = controller.run_episode(simulation, max_steps=max_steps)
                results.append(
                    {
                        "agent": "heuristic",
                        "model": "pure-math",
                        "level": str(path),
                        "reward": episode_reward,
                        "score": simulation.score,
                        "steps": simulation.steps,
                    }
                )
        else:
            raise ValueError(f"Unknown agent: {agent}")

    return results
