"""Genetic-algorithm trainer."""

from __future__ import annotations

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
    level_path: Path | str,
    models_dir: Path | str,
    config: GAConfig = GAConfig(),
    resume_from: Path | str | None = None,
    device: str = "auto",
    batched: bool = False,
) -> Population:
    """Run the GA loop, saving the elite models after every generation."""
    level = load_level(level_path)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    population = Population(config, seed=config.seed)
    resume = Path(resume_from) if resume_from is not None else models_dir
    if resume.exists():
        paths = model_files(resume)
        if paths:
            population.load_models(paths)
            print(f"Resumed with {len(paths)} models from {resume}")

    start_generation = latest_generation(models_dir)

    def make_sim():
        return Simulation(level)

    try:
        for offset in range(config.generations):
            generation = start_generation + offset
            if batched:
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
    level_path: Path | str,
    max_steps: int = 1_500,
    threshold: float = 0.5,
    device: str = "auto",
    visualize: bool = True,
    seed: int | None = None,
) -> tuple[float, dict]:
    """Run a saved GA policy on a level and return ``(reward, info)``.

    Works with both the new checkpoints and the plain ``state_dict`` files
    produced by the original project.
    """
    resolved = device
    if resolved == "auto":
        import torch

        resolved = "cuda" if torch.cuda.is_available() else "cpu"

    model = PolicyNet.load(model_path, device=resolved)
    level = load_level(level_path)
    simulation = Simulation(level, config=SimulationConfig(max_steps=max_steps))
    observation = simulation.reset(seed=seed)

    if visualize:
        import pygame

        pygame.init()
        pygame.display.set_mode((int(level.proportions[0]), int(level.proportions[1])))
        pygame.display.set_caption("GA driver - Q to quit")
        clock = pygame.time.Clock()

    total_reward = 0.0
    terminated = truncated = False
    try:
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
    finally:
        if visualize:
            pygame.quit()

    info = {
        "score": simulation.score,
        "steps": simulation.steps,
        "terminated": terminated,
        "truncated": truncated,
        "device": resolved,
    }
    print(
        f"GA model on {Path(level_path).name}: reward {total_reward:.3f}, "
        f"score {info['score']}, steps {info['steps']} ({resolved})"
    )
    return total_reward, info
