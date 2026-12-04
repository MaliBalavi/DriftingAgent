"""Plot GA fitness over generations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATTERN = re.compile(r"model_rank(\d+)_fitness(-?[0-9]*\.?[0-9]+)\.pth")


@dataclass(frozen=True, slots=True)
class ModelInfo:
    generation: int
    rank: int
    fitness: float
    path: Path


def collect_models(base_dir: Path | str = Path("models")) -> list[ModelInfo]:
    """Find all saved elite models beneath ``base_dir``."""
    base_dir = Path(base_dir)
    result: list[ModelInfo] = []
    for file in base_dir.rglob("model_rank*_fitness*.pth"):
        match = DEFAULT_PATTERN.fullmatch(file.name)
        if match is None or not file.parent.name.isdigit():
            continue
        rank, fitness = match.groups()
        result.append(
            ModelInfo(
                generation=int(file.parent.name),
                rank=int(rank),
                fitness=float(fitness),
                path=file,
            )
        )
    return sorted(result, key=lambda item: (item.generation, item.rank))


def best_per_generation(models: list[ModelInfo]) -> tuple[list[int], list[float]]:
    """Return ``(generations, best_fitness)`` sorted by generation."""
    best: dict[int, float] = {}
    for model in models:
        best[model.generation] = max(best.get(model.generation, float("-inf")), model.fitness)
    generations = sorted(best)
    return generations, [best[generation] for generation in generations]


def plot_fitness(models: list[ModelInfo], output: Path | str = "models_plot.png") -> Path:
    """Save a scatter plot of every model plus a line for the best per generation."""
    import matplotlib.pyplot as plt

    output = Path(output)
    generations, best = best_per_generation(models)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(
        [model.generation for model in models],
        [model.fitness for model in models],
        s=20,
        alpha=0.5,
        label="saved models",
    )
    axis.plot(generations, best, color="tab:red", linewidth=2, label="best per generation")
    axis.set(xlabel="Generation", ylabel="Fitness", title="GA fitness over generations")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(f"Saved plot to {output}")
    return output
