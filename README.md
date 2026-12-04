# DriftingAgent

A tidy, installable rewrite of [clean-igrica](https://github.com/MaliBalavi/clean-igrica) (formerly published as `clean-igrica-v2`): a 2D top-down self-driving car simulator with three ways to train an agent — a genetic algorithm, PPO, and behaviour cloning from human recordings.

The original project worked, but it was hard to approach: duplicated constants, wildcard imports, hundreds of lines of commented-out code, broken paths, and a few real bugs. This version keeps every feature while making the code readable, typed, testable and reusable from both the CLI and Python.

## What changed

| Area | Before | Now |
| --- | --- | --- |
| Structure | loose scripts, `ClassesML2.py` god-module | installable `clean_igrica` package with focused modules |
| Duplication | `ray_number`, `parametri`, `stanja`, limits repeated in ~8 files | one `config.py` with dataclasses and constants |
| Imports | `from X import *` everywhere | explicit imports, heavy deps imported lazily |
| Geometry | ray objects created per frame, intersections computed twice | single cross-product routine + AABB culling |
| Observations | ray distance `0` mapped to `0.5`; inconsistent velocity scaling | all values in `[0, 1]`, documented and tested |
| Bugs | `check_number` unset, `subdirs_exists = False`, `run`/`running` typo, double-sigmoid loss | fixed (see `tests/`) |
| Data | opaque pickles | readable JSON; legacy pickles accepted and migratable |
| Docs | none | this README + docstrings on every module |
| Quality | no tests, no lint config | 20 tests, Ruff config, CLI |

## Features

- **Simulator** — deterministic car physics (thrust, friction, braking, steering), 7-ray sensor fans in two directions, wall collisions, checkpoint gates, optional quadrant culling.
- **Genetic algorithm** — population, elitism, mutation, optional GPU-batched evaluation, per-generation checkpointing and resumption.
- **PPO** — gymnasium environment + stable-baselines3 trainer and visual rollout, with a staged reward curriculum that advances when learning plateaus.
- **Behaviour cloning** — learns from human demonstrations, with optional balancing of rare steering/braking frames.
- **Tools** — interactive level editor, recorder, replay/manual drive, fitness plots.

## Installation

```bash
git clone https://github.com/MaliBalavi/DriftingAgent.git
cd DriftingAgent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"          # or: .[sim] / .[ga] / .[ppo] / .[tools]
```

The core simulator has **no third-party dependencies**. Install only what you use. Python 3.10+ is supported.

> On Python 3.14, pygame currently has no prebuilt wheel and needs SDL development headers to build. Use Python 3.12/3.13 for the visual tools if you hit `sdl-config` errors.

## Quick start

```bash
# Train with the genetic algorithm (2 individuals, 1 generation), then plot fitness
clean-igrica ga --pop-size 2 --generations 1 --steps 50 --batched
clean-igrica plot

# Watch a trained GA model on a level (or add --headless to just score it)
clean-igrica ga run --model models/0/model_rank1_fitness1.23.pth \
  --level src/clean_igrica/data/levels/11.json

# Train a PPO agent and watch it
clean-igrica ppo train --timesteps 50000
clean-igrica ppo run

# Learn from the bundled human recordings
clean-igrica supervised --epochs 20

# Inspect bundled data
clean-igrica info src/clean_igrica/data/levels/11.json

# Interactive tools (require a display)
clean-igrica drive
clean-igrica record
clean-igrica replay src/clean_igrica/data/recordings/1.json
clean-igrica editor --index 12
```

Every command supports `--help`. You can also run `python -m clean_igrica <command>` without installing.

### CLI commands

| Command | Purpose |
| --- | --- |
| `ga` | Evolve policies; resume from the newest generation automatically |
| `ga run` | Watch or score a saved GA policy (`.pth`) on a level |
| `ppo train` / `ppo run` | Train or visually evaluate a PPO policy |
| `supervised` | Behaviour cloning from recorded frames |
| `record` | Record WASD/Space demonstrations to JSON |
| `replay` / `drive` | Replay a recording / drive manually |
| `editor` | Draw walls, spawn point and checkpoints |
| `plot` | Fitness scatter + best-per-generation line |
| `migrate levels\|recordings` | Convert legacy `.pkl` files to JSON |
| `info` | Summarise a level or recording |

## Python API

```python
from clean_igrica.config import CarSpec, SimulationConfig
from clean_igrica.envs.ppo import env_factory
from clean_igrica.tools.levels import load_level
from clean_igrica.world import Simulation

level = load_level("src/clean_igrica/data/levels/11.json")
sim = Simulation(level, CarSpec(), SimulationConfig(max_steps=1500))
observation = sim.reset()
result = sim.step([True, False, False, False])  # gas
print(result.reward, result.terminated, result.info)
```

`Simulation` is the single source of truth: the GA population, the legacy gym wrapper and the gymnasium/PPO wrapper all delegate to it.

### Observation layout (24 floats, all in `[0, 1]`)

| Indices | Meaning |
| --- | --- |
| 0–5 | car mass, length, width, friction, brake multiplier, pull |
| 6–9 | sin/cos of heading, velocity x/y (symmetric range `[-max, max]`) |
| 10–16 | ray distances relative to the car's heading |
| 17–23 | ray distances relative to the direction of motion |

Actions are four independent binary flags: `[gas, brake, left, right]`.

## Project layout

```
src/clean_igrica/
  config.py          constants + CarSpec, SimulationConfig, GA/PPO/Supervised configs
  geometry.py        Segment, intersection math, ray casting, quadrant helpers
  world.py           Level, Car, Simulation, StepResult
  rewards.py         three reward stages + plateau-driven curriculum
  compat.py          loader for the original pickled data
  agents/            PolicyNet, Population, batched forward pass
  envs/              gymnasium adapter + legacy gym adapter
  training/          ga.py, ppo.py, supervised.py
  tools/             levels, editor, recorder, replay, plotter
  data/              bundled JSON levels, recordings, PNG previews and legacy pickles
tests/               dependency-free unit tests
```

## Data and backward compatibility

- Levels are JSON (`data/levels/*.json`). The original `.pkl` levels are bundled under `data/legacy/` and can be loaded directly or converted with `clean-igrica migrate levels`.
- Recordings are JSON with a `frames` list of `{"state": [...], "action": [...], "pose": {...}}` plus the `level` they were made on. Replay restores the stored pose and checks every simulated observation against the recording, printing a warning if they diverge.
- Legacy recordings are accepted and their states are migrated to the corrected ray normalisation on load. They contain no pose, so replay warns that it starts from the level spawn and may not reproduce the original run. This is why old recordings can look different from what you drove — re-record with `clean-igrica record` for faithful playback.
- Old GA checkpoints (plain `state_dict`) load fine; new checkpoints additionally store architecture metadata.

## Development

```bash
python -m pytest          # unit tests
python -m ruff check src tests
python -m ruff format --check src tests
```

Tests cover geometry, physics, observation ranges, reward stages, JSON round-trips, legacy migration and the CLI. The training paths were smoke-tested with torch, gymnasium and stable-baselines3.

## License

MIT.
