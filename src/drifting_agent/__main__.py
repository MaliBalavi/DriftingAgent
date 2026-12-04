"""Command-line interface: ``python -m drifting_agent <command>``."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from . import __version__
from .config import (
    DATA_DIR,
    DEFAULT_CAR,
    DEFAULT_LEVEL,
    DEFAULT_MODELS_DIR,
    DEFAULT_RECORDINGS_DIR,
    GAConfig,
    PPOConfig,
    SupervisedConfig,
)


def _ga(args: argparse.Namespace) -> None:
    from .tools.levels import resolve_levels
    from .training.ga import train

    config = GAConfig(
        population_size=args.pop_size,
        generations=args.generations if args.generations is not None else args.epochs,
        steps_per_episode=args.steps,
        mutation_rate=args.mutation_rate,
        mutation_strength=args.mutation_strength,
        elite_fraction=args.elite_fraction,
        device=args.device,
    )
    if args.levels:
        paths = resolve_levels(args.levels)
        train(
            levels=paths,
            models_dir=args.models_dir,
            config=config,
            resume_from=args.resume,
            device=args.device,
            batched=args.batched,
            level_mode=args.level_mode,
        )
    else:
        train(
            level_path=args.level,
            models_dir=args.models_dir,
            config=config,
            resume_from=args.resume,
            device=args.device,
            batched=args.batched,
        )


def _ga_run(args: argparse.Namespace) -> None:
    from .training.ga import run_model

    run_model(
        model_path=args.model,
        levels=args.levels if args.levels else [args.level],
        max_steps=args.steps,
        threshold=args.threshold,
        device=args.device,
        visualize=not args.headless,
        episodes=args.episodes,
    )


def _ppo_train(args: argparse.Namespace) -> None:
    from .training.ppo import train

    train(
        model_path=args.model,
        level_path=args.level if not args.levels else None,
        config=PPOConfig(
            total_timesteps=args.timesteps
            if args.timesteps is not None
            else PPOConfig.total_timesteps,
            device=args.device,
        ),
        levels=args.levels,
    )


def _ppo_run(args: argparse.Namespace) -> None:
    from .training.ppo import run

    run(model_path=args.model, level_path=args.level, max_steps=args.steps, device=args.device)


def _supervised(args: argparse.Namespace) -> None:
    from .training.supervised import train

    train(
        recordings_dir=args.recordings,
        output=args.output,
        config=SupervisedConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            gas_keep_fraction=args.gas_keep_fraction,
        ),
    )


def _record(args: argparse.Namespace) -> None:
    from .tools.recorder import Recorder, RecorderConfig

    Recorder(
        RecorderConfig(level=args.level, output_dir=args.output_dir, car_spec=DEFAULT_CAR)
    ).run()


def _replay(args: argparse.Namespace) -> None:
    from .tools.replay import replay

    replay(args.level, args.recording, fps=args.fps, verify=not args.no_verify)


def _drive(args: argparse.Namespace) -> None:
    from .tools.replay import drive

    drive(args.level)


def _editor(args: argparse.Namespace) -> None:
    from .tools.editor import EditorConfig, LevelEditor

    LevelEditor(
        EditorConfig(
            output_dir=args.output_dir,
            index=args.index,
            width=args.width,
            height=args.height,
        )
    ).run()


def _heuristic_run(args: argparse.Namespace) -> None:
    from .agents.heuristic import run as run_heuristic

    run_heuristic(
        args.level,
        episodes=args.episodes,
        max_steps=args.steps,
        brake_margin=args.brake_margin,
        brake_speed_gain=args.brake_speed_gain,
        lookahead=args.lookahead,
        wall_weight=args.wall_weight,
        goal_weight=args.goal_weight,
        device=args.device,
        visualize=not args.headless,
    )


def _evaluate(args: argparse.Namespace) -> None:
    from .training.evaluate import evaluate

    if args.agent == "heuristic":
        results = evaluate(
            agent="heuristic",
            level_paths=args.levels if args.levels else [args.level],
            episodes=args.episodes,
            max_steps=args.steps,
        )
    else:
        if args.model is None:
            raise SystemExit(f"--model is required for the {args.agent} agent")
        results = evaluate(
            agent=args.agent,
            model_path=args.model,
            level_paths=args.levels if args.levels else [args.level],
            episodes=args.episodes,
            max_steps=args.steps,
            threshold=args.threshold,
            device=args.device,
        )
    for result in results:
        print(
            f"{result['agent']} {result['model']} on {Path(result['level']).name}: "
            f"reward {result['reward']:.3f}, score {result['score']}"
        )


def _levels(args: argparse.Namespace) -> None:
    from .tools.levels import describe_level, load_level, resolve_levels

    levels = resolve_levels(
        [args.dir] if args.dir is not None else [DEFAULT_LEVEL],
        recursive=args.recursive,
    )
    for level_path in levels:
        print(describe_level(load_level(level_path)))


def _plot(args: argparse.Namespace) -> None:
    from .tools.plotter import collect_models, plot_fitness

    models = collect_models(args.models_dir)
    if not models:
        raise SystemExit(f"No saved models found in {args.models_dir}")
    print(f"Found {len(models)} saved models.")
    plot_fitness(models, args.output)


def _migrate(args: argparse.Namespace) -> None:
    from .tools.levels import migrate_legacy_levels, migrate_legacy_recordings

    legacy = DATA_DIR / "legacy"
    source = args.source or legacy / args.kind
    destination = args.destination or DATA_DIR / args.kind
    if args.kind == "levels":
        paths = migrate_legacy_levels(source, destination)
    else:
        paths = migrate_legacy_recordings(source, destination)
    print(f"Converted {len(paths)} files to {destination}")


def _show(args: argparse.Namespace) -> None:
    from .tools.levels import describe_level, describe_recording, load_level, load_recording

    kind = args.kind
    if kind == "auto":
        kind = "recording" if "record" in str(args.path).lower() else "level"
    if kind == "recording":
        print(describe_recording(load_recording(args.path)))
    else:
        print(describe_level(load_level(args.path)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drifting-agent",
        description=(
            "Self-driving car simulator with GA, PPO, imitation learning "
            "and a pure-math agent."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- GA -----------------------------------------------------------------
    ga = subparsers.add_parser("ga", help="Evolve policies with a genetic algorithm")
    ga.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    ga.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ga.add_argument("--resume", type=Path, default=None)
    ga.add_argument("--generations", type=int, default=None)
    ga.add_argument("--epochs", type=int, default=None, help="Alias for --generations")
    ga.add_argument("--pop-size", type=int, default=GAConfig.population_size)
    ga.add_argument("--steps", type=int, default=GAConfig.steps_per_episode)
    ga.add_argument("--mutation-rate", type=float, default=GAConfig.mutation_rate)
    ga.add_argument("--mutation-strength", type=float, default=GAConfig.mutation_strength)
    ga.add_argument("--elite-fraction", type=float, default=GAConfig.elite_fraction)
    ga.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ga.add_argument("--batched", action="store_true", help="Evaluate the whole population at once")
    ga.add_argument("--levels", type=Path, nargs="+", default=None, help="Tracks to train on")
    ga.add_argument(
        "--level-mode",
        choices=("rotate", "all"),
        default="rotate",
        help="How multiple levels are used: rotate per individual, or average fitness",
    )
    ga.add_argument("--seed", type=int, default=GAConfig.seed)
    ga.set_defaults(func=_ga)
    ga_sub = ga.add_subparsers(dest="ga_command")
    ga_run = ga_sub.add_parser("run", help="Watch or evaluate a saved GA policy")
    ga_run.add_argument("--model", type=Path, required=True, help="Path to a .pth model")
    ga_run.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    ga_run.add_argument("--steps", type=int, default=1_500)
    ga_run.add_argument("--threshold", type=float, default=0.5)
    ga_run.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ga_run.add_argument("--headless", action="store_true", help="No pygame window; just score it")
    ga_run.add_argument("--levels", type=Path, nargs="+", default=None, help="Tracks to run on")
    ga_run.add_argument("--episodes", type=int, default=1, help="Runs per level")
    ga_run.set_defaults(func=_ga_run)

    # -- PPO ----------------------------------------------------------------
    ppo = subparsers.add_parser("ppo", help="Train or watch a PPO agent")
    ppo_sub = ppo.add_subparsers(dest="ppo_command", required=True)
    ppo_train = ppo_sub.add_parser("train", help="Train a PPO policy")
    ppo_train.add_argument("--model", type=Path, default=Path("models/ppo_model"))
    ppo_train.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    ppo_train.add_argument("--timesteps", type=int, default=PPOConfig.total_timesteps)
    ppo_train.add_argument(
        "--epochs", type=int, default=None, dest="timesteps", help="Alias for --timesteps"
    )
    ppo_train.add_argument("--levels", type=Path, nargs="+", default=None)
    ppo_train.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ppo_train.set_defaults(func=_ppo_train)
    ppo_run = ppo_sub.add_parser("run", help="Watch a trained PPO policy")
    ppo_run.add_argument("--model", type=Path, default=Path("models/ppo_model.zip"))
    ppo_run.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    ppo_run.add_argument("--steps", type=int, default=PPOConfig.max_steps)
    ppo_run.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ppo_run.set_defaults(func=_ppo_run)

    # -- Imitation learning -------------------------------------------------
    supervised = subparsers.add_parser("supervised", help="Clone human demonstrations")
    supervised.add_argument("--recordings", type=Path, default=DEFAULT_RECORDINGS_DIR)
    supervised.add_argument("--output", type=Path, default=Path("models/supervised.pth"))
    supervised.add_argument("--epochs", type=int, default=SupervisedConfig.epochs)
    supervised.add_argument("--batch-size", type=int, default=SupervisedConfig.batch_size)
    supervised.add_argument("--learning-rate", type=float, default=SupervisedConfig.learning_rate)
    supervised.add_argument("--gas-keep-fraction", type=float, default=1.0)
    supervised.set_defaults(func=_supervised)

    # -- Tools --------------------------------------------------------------
    record = subparsers.add_parser("record", help="Record a human demonstration")
    record.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    record.add_argument("--output-dir", type=Path, default=Path("recordings"))
    record.set_defaults(func=_record)

    replay_parser = subparsers.add_parser("replay", help="Play back a recording")
    replay_parser.add_argument("recording", type=Path)
    replay_parser.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    replay_parser.add_argument("--fps", type=int, default=30)
    replay_parser.add_argument(
        "--no-verify", action="store_true", help="Skip observation-matching check"
    )
    replay_parser.set_defaults(func=_replay)

    drive = subparsers.add_parser("drive", help="Drive the car manually")
    drive.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    drive.set_defaults(func=_drive)

    editor = subparsers.add_parser("editor", help="Draw a new level")
    editor.add_argument("--output-dir", type=Path, default=Path("levels"))
    editor.add_argument("--index", type=int, default=11)
    editor.add_argument("--width", type=int, default=2_000)
    editor.add_argument("--height", type=int, default=1_200)
    editor.set_defaults(func=_editor)

    plot = subparsers.add_parser("plot", help="Plot GA fitness")
    plot.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    plot.add_argument("--output", type=Path, default=Path("models_plot.png"))
    plot.set_defaults(func=_plot)

    heuristic = subparsers.add_parser("heuristic", help="Pure-math wall-clearance driving agent")
    heuristic_sub = heuristic.add_subparsers(dest="heuristic_command", required=True)
    heuristic_run = heuristic_sub.add_parser("run", help="Drive the car with the pure-math agent")
    heuristic_run.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    heuristic_run.add_argument("--episodes", type=int, default=1)
    heuristic_run.add_argument("--steps", type=int, default=1_500)
    heuristic_run.add_argument("--brake-margin", type=float, default=40.0)
    heuristic_run.add_argument("--brake-speed-gain", type=float, default=2.0)
    heuristic_run.add_argument("--lookahead", type=float, default=120.0)
    heuristic_run.add_argument("--wall-weight", type=float, default=1.0)
    heuristic_run.add_argument("--goal-weight", type=float, default=1.0)
    heuristic_run.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    heuristic_run.add_argument(
        "--headless", action="store_true", help="No pygame window; just score it"
    )
    heuristic_run.set_defaults(func=_heuristic_run)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a trained agent on levels")
    evaluate.add_argument("--agent", choices=("ga", "ppo", "heuristic"), required=True)
    evaluate.add_argument(
        "--model", type=Path, default=None, help="Required for ga/ppo, unused for heuristic"
    )
    evaluate.add_argument("--levels", type=Path, nargs="+", default=None)
    evaluate.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    evaluate.add_argument("--episodes", type=int, default=1)
    evaluate.add_argument("--steps", type=int, default=1_500)
    evaluate.add_argument("--threshold", type=float, default=0.5)
    evaluate.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    evaluate.add_argument(
        "--headless", action="store_true", default=True, help="Evaluation never renders"
    )
    evaluate.set_defaults(func=_evaluate)

    levels_parser = subparsers.add_parser("levels", help="List available levels")
    levels_parser.add_argument("--dir", type=Path, default=DEFAULT_LEVEL.parent)
    levels_parser.add_argument("--recursive", action="store_true")
    levels_parser.set_defaults(func=_levels)

    migrate = subparsers.add_parser("migrate", help="Convert legacy pickle data to JSON")
    migrate.add_argument("kind", choices=("levels", "recordings"))
    migrate.add_argument("--source", type=Path, default=None)
    migrate.add_argument("--destination", type=Path, default=None)
    migrate.set_defaults(func=_migrate)

    info = subparsers.add_parser("info", help="Describe a level or recording")
    info.add_argument("path", type=Path)
    info.add_argument("--kind", choices=("auto", "level", "recording"), default="auto")
    info.set_defaults(func=_show)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], None] = args.func
    handler(args)


if __name__ == "__main__":
    main()
