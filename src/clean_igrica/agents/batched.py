"""Vectorised forward pass for evaluating many GA individuals at once."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F

from .policy import PolicyNet


def batched_linear(
    inputs: torch.Tensor, weights: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """Batched ``inputs @ W.T + b`` for per-individual weights."""
    return torch.bmm(weights, inputs.unsqueeze(2)).squeeze(2) + biases


def batched_forward(
    states: torch.Tensor,
    models: Sequence[PolicyNet],
    device: str = "cpu",
) -> torch.Tensor:
    """Forward-pass ``models`` in one go, returning ``[B, 4]`` probabilities.

    All models must share the same architecture; their parameters are stacked
    into batched tensors, which is dramatically faster than looping over
    individual modules on a GPU.
    """
    states = states.to(device)
    layers = [list(model.layers) for model in models]

    x = states
    for index in range(len(layers[0]) - 1):
        weights = torch.stack([layer[index].weight.data for layer in layers]).to(device)
        biases = torch.stack([layer[index].bias.data for layer in layers]).to(device)
        x = F.relu(batched_linear(x, weights, biases))

    last = len(layers[0]) - 1
    weights = torch.stack([layer[last].weight.data for layer in layers]).to(device)
    biases = torch.stack([layer[last].bias.data for layer in layers]).to(device)
    return torch.sigmoid(batched_linear(x, weights, biases))
