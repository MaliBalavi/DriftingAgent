import argparse

from drifting_agent.__main__ import build_parser, main
from drifting_agent.config import DATA_DIR, DEFAULT_LEVEL


def test_parser_builds_all_commands() -> None:
    parser = build_parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    assert set(subparsers.choices) == {
        "ga",
        "ppo",
        "supervised",
        "record",
        "replay",
        "drive",
        "editor",
        "plot",
        "heuristic",
        "evaluate",
        "levels",
        "migrate",
        "info",
    }


def test_cli_defaults_are_plain_values() -> None:
    """Regression: slotted config dataclasses used to expose descriptors here."""
    parser = build_parser()
    ga_args = parser.parse_args(["ga"])
    assert isinstance(ga_args.pop_size, int)
    assert isinstance(ga_args.elite_fraction, float)
    supervised_args = parser.parse_args(["supervised"])
    assert isinstance(supervised_args.batch_size, int)
    ppo_args = parser.parse_args(["ppo", "train"])
    assert isinstance(ppo_args.timesteps, int)


def test_editor_defaults_to_the_bundled_levels_folder() -> None:
    parser = build_parser()
    editor_args = parser.parse_args(["editor"])
    assert editor_args.output_dir == DATA_DIR / "levels"


def test_info_command_on_bundled_level(capsys) -> None:
    main(["info", str(DEFAULT_LEVEL)])
    output = capsys.readouterr().out
    assert "walls" in output
    assert "checkpoints" in output
