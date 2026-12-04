"""Genetic-algorithm trainer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..agents import PolicyNet, Population
from ..config import GAConfig, SimulationConfig
from ..tools.levels import load_level
from ..world import Simulation


def latest_generation(directory: Path) -> int:
    """Highest numeric subdirectory name, or ``0`` when there is none."""
    if not directory.is_dir():
        return 0
    numbers = [
        int(item.name) for item in directory.iterdir() if item.is_dir() and item.name.isdigit()
    ]
    return max(numbers, default=0)


def model_files(path: Path) -> list[Path]:
    """``.pth`` files directly in ``path``, descending into the newest numeric subdir."""
    found = sorted(path.glob("*.pth"))
    if found:
        return found
    subdirectories = [item for item in path.iterdir() if item.is_dir() and item.name.isdigit()]
    if subdirectories:
        newest = max(subdirectories, key=lambda item: int(item.name))
        return sorted(newest.glob("*.pth"))
    return []


def train(
    *,
    level_path: Path | str | None = None,
    models_dir: Path | str,
    config: GAConfig = GAConfig(),
    resume_from: Path | str | None = None,
    device: str = "auto",
    batched: bool = False,
    level_mode: str = "rotate",
    levels: Sequence[Path | str] | None = None,
) -> Population:
    """Run the GA loop, saving the elite models after every generation.

    ``levels`` lists the tracks to train on (files or directories, resolved by
    :func:`drifting_agent.tools.levels.resolve_levels`).  ``--level`` keeps working
    for a single track.  ``level_mode="rotate"`` assigns each individual a
    different track, ``level_mode="all"`` averages fitness over all tracks.
    """
    paths = [level_path] if level_path is not None else list(levels or [])
    level_objects = [load_level(path) for path in paths]
    if not level_objects:
        raise ValueError("GA training needs at least one level.")

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    population = Population(config, seed=config.seed)
    resume = Path(resume_from) if resume_from is not None else models_dir
    if resume.exists():
        found = model_files(resume)
        if found:
            population.load_models(found)
            print(f"Resumed with {len(found)} models from {resume}")

    start_generation = latest_generation(models_dir)

    def make_sim(index: int) -> Simulation:
        return Simulation(level_objects[(index + start_generation) % len(level_objects)])

    try:
        for offset in range(config.generations):
            generation = start_generation + offset
            if level_mode == "all":
                fitness_sum = [0.0] * len(population.models)
                for level_object in level_objects:
                    population.evaluate(
                        lambda index, lvl=level_object: Simulation(lvl),
                        device=device,
                    )
                    fitness_sum = [
                        previous + current
                        for previous, current in zip(fitness_sum, population.fitnesses, strict=True)
                    ]
                population.fitnesses = [total / len(level_objects) for total in fitness_sum]
            elif batched:
                population.evaluate_batched(make_sim, device=device)
            else:
                population.evaluate(make_sim, device=device)

            best_model, fitness = population.best_model()
            target = models_dir / str(generation)
            population.save_best(target)
            print(
                f"Generation {generation}: best fitness {fitness:.3f} "
                f"({len(population.models)} individuals)"
            )
            population.next_generation()
    except KeyboardInterrupt:
        print("Interrupted - final population kept in memory.")

    return population


def run_model(
    *,
    model_path: Path | str,
    level_path: Path | str | None = None,
    max_steps: int = 1_500,
    threshold: float = 0.5,
    device: str = "auto",
    visualize: bool = True,
    seed: int | None = None,
    levels: Sequence[Path | str] | None = None,
    episodes: int = 1,
) -> tuple[float, list[dict]]:
    """Run a saved GA policy on one or more levels, return per-level results."""
    resolved = device
    if resolved == "auto":
        import torch

        resolved = "cuda" if torch.cuda.is_available() else "cpu"

    model = PolicyNet.load(model_path, device=resolved)
    paths = [level_path] if level_path is not None else list(levels or [])
    level_objects = [load_level(path) for path in paths]
    if not level_objects:
        raise ValueError("GA run needs at least one level.")

    results: list[dict] = []
    for level_object in level_objects:
        level = level_object
        total_reward = 0.0
        terminated = truncated = False
        for _ in range(episodes):
            simulation = Simulation(level, config=SimulationConfig(max_steps=max_steps))
            observation = simulation.reset(seed=seed)
            total_reward = 0.0
            terminated = truncated = False
            if visualize:
                import pygame

                pygame.init()
                pygame.display.set_mode((int(level.proportions[0]), int(level.proportions[1])))
                pygame.display.set_caption("GA driver - Q to quit")
                clock = pygame.time.Clock()

            for _ in range(max_steps):
                if visualize:
                    if any(
                        event.type == pygame.QUIT
                        or (event.type == pygame.KEYDOWN and event.key == pygame.K_q)
                        for event in pygame.event.get()
                    ):
                        break

                action = model.act(observation, threshold=threshold, device=resolved)
                result = simulation.step(action)
                observation = result.observation
                total_reward += result.reward
                terminated, truncated = result.terminated, result.truncated

                if visualize:
                    simulation.render()
                    pygame.display.flip()
                    clock.tick(level.fps)
                if terminated or truncated:
                    break

        results.append(
            {
                "level": str(level),
                "reward": total_reward,
                "score": simulation.score,
                "steps": simulation.steps,
                "terminated": terminated,
                "truncated": truncated,
                "device": resolved,
            }
        )

    mean_reward = sum(result["reward"] for result in results) / len(results)
    print(
        f"GA model: mean reward {mean_reward:.3f} over {len(results)} level run(s), "
        f"device {resolved}"
    )
    return mean_reward, results
