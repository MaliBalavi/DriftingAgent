"""Behaviour cloning from human recordings."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..agents import PolicyNet
from ..config import SupervisedConfig
from ..tools.levels import collect_recordings


def balance(
    records: list[tuple[list[float], list[bool]]],
    gas_keep_fraction: float,
    seed: int,
) -> list[tuple[list[float], list[bool]]]:
    """Keep rare steering/braking frames and a fraction of gas-only frames."""
    if gas_keep_fraction >= 1.0:
        return records
    rng = random.Random(seed)
    balanced = []
    for state, action in records:
        if action[1] or action[2] or action[3] or rng.random() < gas_keep_fraction:
            balanced.append((state, action))
    return balanced


def train(
    *,
    recordings_dir: Path | str,
    output: Path | str,
    config: SupervisedConfig = SupervisedConfig(),
    device: str = "auto",
) -> Path:
    """Train a policy from every recording in ``recordings_dir``."""
    records = collect_recordings(recordings_dir)
    if not records:
        raise ValueError(f"No recordings found in {recordings_dir}")
    records = balance(records, config.gas_keep_fraction, config.seed)

    states = torch.tensor([state for state, _ in records], dtype=torch.float32)
    actions = torch.tensor(
        [[float(value) for value in action] for _, action in records], dtype=torch.float32
    )

    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(len(records), generator=generator).tolist()
    split = max(1, int(len(records) * config.validation_fraction))
    val_indices, train_indices = indices[:split], indices[split:]

    train_loader = DataLoader(
        TensorDataset(states[train_indices], actions[train_indices]),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_X, val_y = states[val_indices], actions[val_indices]

    resolved_device = "cuda" if torch.cuda.is_available() else "cpu" if device == "auto" else device
    model = PolicyNet(states.shape[1]).to(resolved_device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    print(f"Training on {len(train_indices)} frames, validating on {len(val_indices)}")
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        for batch_states, batch_actions in train_loader:
            batch_states = batch_states.to(resolved_device)
            batch_actions = batch_actions.to(resolved_device)
            optimizer.zero_grad()
            loss = criterion(model.logits(batch_states), batch_actions)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_states)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(
                model.logits(val_X.to(resolved_device)), val_y.to(resolved_device)
            ).item()
        average = epoch_loss / max(1, len(train_indices))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:>4}/{config.epochs} - loss {average:.5f} - val {val_loss:.5f}")

    output = Path(output)
    model.save(output)
    print(f"Saved model to {output}")
    return output
