"""Genetic-algorithm population: elitism, cloning and mutation."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import torch

from ..config import INPUT_COUNT, GAConfig
from ..world import Simulation
from .batched import batched_forward
from .policy import PolicyNet


class Population:
    """A pool of policies evolved by selection + mutation."""

    def __init__(
        self,
        config: GAConfig = GAConfig(),
        input_size: int = INPUT_COUNT,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.input_size = input_size
        self.rng = random.Random(seed)
        self.models: list[PolicyNet] = [
            PolicyNet(input_size) for _ in range(config.population_size)
        ]
        self.fitnesses: list[float] = [0.0] * config.population_size
        self.generation = 0

    # -- evaluation ---------------------------------------------------------
    def evaluate(
        self,
        make_sim: Callable[[int], Simulation],
        *,
        device: str = "auto",
    ) -> None:
        """Evaluate each model in its own fresh environment."""
        device = self._device(device)
        for index, model in enumerate(self.models):
            self.fitnesses[index] = model.run_episode(
                make_sim,
                threshold=self.config.action_threshold,
                max_steps=self.config.steps_per_episode,
                device=device,
                episode_index=index,
            )

    def evaluate_batched(
        self,
        make_sim: Callable[[int], Simulation],
        *,
        device: str = "auto",
    ) -> None:
        """Evaluate all models together with one batched network forward."""
        device = self._device(device)
        simulations = [make_sim(index) for index in range(len(self.models))]
        for simulation in simulations:
            simulation.reset()

        self.fitnesses = [0.0] * len(self.models)
        done = [False] * len(self.models)

        for _ in range(self.config.steps_per_episode):
            if all(done):
                break
            observations = torch.stack(
                [
                    torch.as_tensor(simulation.observe(), dtype=torch.float32)
                    for simulation in simulations
                ]
            )
            probabilities = batched_forward(observations, self.models, device=device)
            actions = (probabilities > self.config.action_threshold).int().cpu().tolist()

            for index, (simulation, action) in enumerate(zip(simulations, actions, strict=True)):
                if done[index]:
                    continue
                result = simulation.step(action)
                self.fitnesses[index] += result.reward
                done[index] = result.terminated or result.truncated

    def _device(self, device: str) -> str:
        if device != "auto":
            return device
        return "cuda" if torch.cuda.is_available() else "cpu"

    # -- evolution ----------------------------------------------------------
    def next_generation(self) -> None:
        """Replace the population with elites plus mutated copies of elites."""
        elite_count = max(1, int(len(self.models) * self.config.elite_fraction))
        ranked = sorted(
            range(len(self.models)), key=lambda index: self.fitnesses[index], reverse=True
        )
        elite = [self.models[index].clone() for index in ranked[:elite_count]]

        children = list(elite)
        while len(children) < len(self.models):
            child = self.rng.choice(elite).clone()
            child.mutate(self.config.mutation_rate, self.config.mutation_strength)
            children.append(child)

        self.models = children
        self.fitnesses = [0.0] * len(self.models)
        self.generation += 1

    def best_model(self) -> tuple[PolicyNet, float]:
        index = max(range(len(self.models)), key=lambda i: self.fitnesses[i])
        return self.models[index], self.fitnesses[index]

    # -- persistence --------------------------------------------------------
    def load_models(self, paths: list[Path], *, device: str = "cpu") -> None:
        """Load an existing population from ``.pth`` files."""
        models = [PolicyNet.load(path, device=device) for path in paths]
        if not models:
            raise ValueError("No model files were provided.")
        self.models = models[: self.config.population_size]
        while len(self.models) < self.config.population_size:
            self.models.append(self.models[-1].clone())
        self.fitnesses = [0.0] * len(self.models)

    def save_best(self, directory: Path | str, top_n: int | None = None) -> list[Path]:
        """Save the fittest individuals and a small metadata index."""
        import json

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        ranked = sorted(
            range(len(self.models)), key=lambda index: self.fitnesses[index], reverse=True
        )
        if top_n is None:
            top_n = max(1, int(len(self.models) * self.config.elite_fraction))
        top_n = min(top_n, len(self.models))

        paths: list[Path] = []
        for rank, index in enumerate(ranked[:top_n], start=1):
            fitness = self.fitnesses[index]
            # Keep the original file-name convention so existing tools work.
            path = directory / f"model_rank{rank}_fitness{fitness:.2f}.pth"
            self.models[index].save(path)
            paths.append(path)

        (directory / "metadata.json").write_text(
            json.dumps(
                {
                    "generation": self.generation,
                    "saved": [
                        {"path": path.name, "fitness": self.fitnesses[index]}
                        for path, index in zip(paths, ranked[:top_n], strict=True)
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return paths
