"""The GA policy network and its helper methods.

The network keeps the original architecture (128-128-64 with four independent
sigmoid outputs) so pre-trained ``.pth`` files from the old project still load.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..config import ACTION_COUNT, INPUT_COUNT
from ..world import Simulation

DEFAULT_HIDDEN = (128, 128, 64)


class PolicyNet(nn.Module):
    """Multi-label policy: one independent probability per action."""

    def __init__(
        self, input_size: int = INPUT_COUNT, hidden: Sequence[int] = DEFAULT_HIDDEN
    ) -> None:
        super().__init__()
        self.input_size = input_size
        sizes = (input_size, *hidden, ACTION_COUNT)
        self.layers = nn.ModuleList(
            nn.Linear(in_features, out_features)
            for in_features, out_features in zip(sizes, sizes[1:], strict=False)
        )

    # -- forward passes -----------------------------------------------------
    def features(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return x

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Raw scores - use with ``BCEWithLogitsLoss`` for stable training."""
        return self.layers[-1](self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Action probabilities in ``[0, 1]`` (used by GA and at inference)."""
        return torch.sigmoid(self.logits(x))

    @torch.no_grad()
    def act(
        self,
        observation: Sequence[float],
        *,
        threshold: float = 0.5,
        device: str = "cpu",
    ) -> list[int]:
        """Discretise the policy output into four ``0/1`` actions."""
        state = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        probabilities = self(state)
        return (probabilities > threshold).int().squeeze(0).cpu().tolist()

    # -- evolutionary helpers ----------------------------------------------
    @torch.no_grad()
    def mutate(self, mutation_rate: float = 0.05, mutation_strength: float = 0.1) -> None:
        """Perturb each weight/bias with probability ``mutation_rate``."""
        for parameter in self.parameters():
            mask = (torch.rand_like(parameter) < mutation_rate).to(parameter.dtype)
            parameter.add_(mask * torch.randn_like(parameter) * mutation_strength)

    def clone(self) -> PolicyNet:
        clone = type(self)(self.input_size, tuple(layer.out_features for layer in self.layers[:-1]))
        clone.load_state_dict(self.state_dict())
        return clone

    # -- persistence --------------------------------------------------------
    def save(self, path: Path | str) -> None:
        """Save architecture metadata together with the weights."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "drifting-agent-policy/1",
                "input_size": self.input_size,
                "hidden": [layer.out_features for layer in self.layers[:-1]],
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu", weights_only: bool = True) -> PolicyNet:
        """Load either a new-format checkpoint or an old plain ``state_dict``."""
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=weights_only)
        except TypeError:  # older torch versions
            checkpoint = torch.load(path, map_location=device)

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            input_size = checkpoint.get("input_size", INPUT_COUNT)
            hidden = checkpoint.get("hidden", DEFAULT_HIDDEN)
            model = cls(input_size, hidden)
            model.load_state_dict(checkpoint["state_dict"])
        else:
            # Old GA checkpoints: infer the input size from the first layer.
            first_weight_shape = next(iter(checkpoint.values())).shape
            model = cls(first_weight_shape[1])
            model.load_state_dict(checkpoint)
        return model.to(device)

    # -- evaluation ---------------------------------------------------------
    def run_episode(
        self,
        make_sim: Callable[[int], Simulation],
        *,
        threshold: float = 0.5,
        max_steps: int = 1_500,
        device: str = "cpu",
        on_step: Callable[[Simulation], None] | None = None,
        episode_index: int = 0,
    ) -> float:
        """Run one episode and return its total reward."""
        simulation = make_sim(episode_index)
        observation = simulation.reset()
        total_reward = 0.0
        device = "cpu" if device == "auto" else device

        for _ in range(max_steps):
            action = self.act(observation, threshold=threshold, device=device)
            result = simulation.step(action)
            observation = result.observation
            total_reward += result.reward
            if on_step is not None:
                on_step(simulation)
            if result.terminated or result.truncated:
                break
        return total_reward
