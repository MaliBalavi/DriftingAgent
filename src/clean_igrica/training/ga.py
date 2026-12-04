"""Genetic-algorithm trainer."""

from __future__ import annotations

from pathlib import Path

from ..agents import Population
from ..config import GAConfig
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
