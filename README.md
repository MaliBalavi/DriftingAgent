# DriftingAgent

**DriftingAgent** is a self-driving car simulator with four kinds of agents: a
genetic algorithm (GA), reinforcement learning with PPO, imitation learning
(behaviour cloning) from human recordings, and a pure-math wall-clearance
controller that needs no training at all.

## Features

- **Simulator** — deterministic car physics (thrust, friction, braking,
  steering), 7-ray sensor fans, wall collisions, checkpoint gates and optional
  quadrant culling.
- **Genetic algorithm** — population, elitism, mutation, batched GPU
  evaluation, per-generation saving and resuming.
- **PPO** — gymnasium environment + stable-baselines3 trainer with a staged
  reward curriculum that advances when learning plateaus.
- **Imitation learning** — behaviour cloning from human demonstrations, with
  optional balancing of rare steering/braking frames.
- **Pure-math agent** — a potential-field driver that brakes by stopping
  distance and steers towards the heading with the best wall clearance /
  checkpoint alignment. No model file, no training, just geometry.
- **Tools** — interactive level editor, recorder, replay, manual drive, fitness
  plots, plus multi-level training and evaluation.

## Installation

```bash
git clone https://github.com/MaliBalavi/DriftingAgent.git
cd DriftingAgent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"          # or: .[sim] / .[ga] / .[ppo] / .[tools]
```

The core simulator has **no third-party dependencies**. Install only what you
use. Python 3.10+ is supported; on 3.14, pygame needs SDL headers or use
3.12/3.13 (`uv venv --python 3.13 .venv` works well).

## Quick start

```bash
# Train with the genetic algorithm, rotating over several levels
drifting-agent ga --levels src/drifting_agent/data/levels/10.json src/drifting_agent/data/levels/11.json \
  --generations 2 --steps 50 --pop-size 2 --batched

# Or average fitness across all listed levels instead of rotating
drifting-agent ga --levels src/drifting_agent/data/levels/10.json src/drifting_agent/data/levels/11.json \
  --level-mode all --generations 2 --steps 50

# Train / watch PPO, clone from recordings, edit, record, replay, evaluate
drifting-agent ppo train --levels src/drifting_agent/data/levels/10.json \
  --model models/ppo_model --epochs 2
drifting-agent supervised --recordings src/drifting_agent/data/recordings --epochs 20

# Pure-math driver: no model needed - brake on wall distance, steer on clearance
drifting-agent heuristic run --level src/drifting_agent/data/levels/11.json --steps 500
drifting-agent evaluate --agent heuristic \
  --levels src/drifting_agent/data/levels/10.json src/drifting_agent/data/levels/11.json

drifting-agent drive --level src/drifting_agent/data/levels/11.json
drifting-agent record --level src/drifting_agent/data/levels/11.json
drifting-agent replay src/drifting_agent/data/recordings/1.json --level src/drifting_agent/data/levels/11.json

drifting-agent ga run --model models/0/model_rank1_fitness0.03.pth \
  --levels src/drifting_agent/data/levels/10.json src/drifting_agent/data/levels/11.json --headless

drifting-agent evaluate --agent ga --model models/0/model_rank1_fitness0.03.pth \
  --levels src/drifting_agent/data/levels/10.json src/drifting_agent/data/levels/11.json --steps 300

drifting-agent plot --models-dir models
drifting-agent levels
```

## Web demo

A self-contained browser viewer lives in `docs/` and is published with GitHub
Pages: **https://malibalavi.github.io/DriftingAgent/**

It reimplements the simulator physics, ray sensors, checkpoint logic and reward
stages in plain ES modules, with no backend and no build step. The site only
runs trained models — it does not train them:

![DriftingAgent browser demo](docs/preview.png)

- choose any model and any level independently;
- bundled entries include one GA demo policy per level (labelled with the level
  it was trained on) plus the pure-math wall-clearance driver;
- pause, restart, switch between fit/follow cameras and show sensor rays;
- import and export policy JSON, and compare every available model on the
  selected level;
- upload any level JSON produced by `drifting-agent editor` to try it in the
  browser for the current session.

Run it locally:

```bash
python -m http.server --directory docs
# open http://localhost:8000
```

Training stays in the Python package: `drifting-agent ga`,
`drifting-agent ppo train` (Stable-Baselines3) and `drifting-agent supervised`
(behaviour cloning). The bundled demo policies are regenerated with
`node tools/train_web_demos.mjs`, a seed sweep over the four bundled levels.

Levels created with `drifting-agent editor` are saved into
`src/drifting_agent/data/levels/`, so Python training and evaluation see them
immediately. The website ships a static snapshot of those levels; use the level
upload control (or rebuild `docs/js/levels.js`) to view a new track there.

## Command reference

| Command | Purpose |
| --- | --- |
| `drifting-agent ga` | Evolve policies; resume from the newest generation automatically; `--levels A B` for multi-level training, `--level-mode rotate|all` |
| `drifting-agent ga run` | Watch or score a saved GA policy on one or more levels (`--episodes`, `--headless`) |
| `drifting-agent ppo train` | Train PPO (multi-level via `--levels`) |
| `drifting-agent ppo run` | Watch a trained PPO policy |
| `drifting-agent supervised` | Behaviour cloning from recordings |
| `drifting-agent heuristic run` | Watch/score the pure-math wall-clearance agent (`--brake-margin`, `--wall-weight`, `--goal-weight`) |
| `drifting-agent record` | Record WASD/Space demonstrations |
| `drifting-agent replay` | Replay a recording (verifies against recorded observations) |
| `drifting-agent drive` | Manual driving |
| `drifting-agent editor` | Draw walls / spawn / checkpoints; saves into the bundled `data/levels/` folder by default |
| `drifting-agent evaluate` | Evaluate a GA/PPO model or the pure-math heuristic across levels |
| `drifting-agent levels` | List available levels |
| `drifting-agent plot` | Plot GA fitness |
| `drifting-agent migrate` | Convert legacy `.pkl` levels / recordings |
| `drifting-agent info` | Describe a level or recording |

Python API equivalent of the CLI:

```python
from drifting_agent.agents import DistanceHeuristic
from drifting_agent.tools.levels import load_level
from drifting_agent.world import Simulation

sim = Simulation(load_level("src/drifting_agent/data/levels/11.json"))
observation = sim.reset()
result = sim.step([True, False, False, False])  # gas: manual action
print(result.reward, result.info)

# Or let the pure-math agent drive:
sim.reset()
controller = DistanceHeuristic()
reward = controller.run_episode(sim, max_steps=1_500)
print(reward, sim.score)
```

## Architecture

```
src/drifting_agent/
  config.py          constants + dataclasses (CarSpec, SimulationConfig, GA/PPO/Supervised configs)
  geometry.py        Segment, intersection math, ray casting, quadrant helpers
  world.py           Level, Car, Simulation, StepResult
  rewards.py         three reward stages + plateau-driven curriculum
  agents/            PolicyNet, Population, batched forward pass, pure-math heuristic
  envs/              gymnasium adapter + legacy gym adapter
  training/          ga.py, ppo.py, supervised.py, evaluate.py
  tools/             levels, editor, recorder, replay, plotter
  data/              bundled levels, recordings, PNG previews, legacy pickles
tests/               unit tests
```

## Data

- Levels: JSON (`data/levels/*.json`); the editor writes new levels there by
  default, so `drifting-agent levels` and every `--level` command see them
  immediately. Legacy `.pkl` levels are imported transparently and converted
  via `drifting-agent migrate levels`.
- Recordings: JSON frames with `{"state", "action", "pose"}` plus the level;
  legacy `.pkl` recordings are migrated on load.

## Development

```bash
python -m pytest          # unit tests
python -m ruff check src tests
python -m ruff format --check src tests
```

## License

MIT.
