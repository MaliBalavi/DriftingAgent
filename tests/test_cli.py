import argparse

from clean_igrica.__main__ import build_parser, main
from clean_igrica.config import DEFAULT_LEVEL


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
        "migrate",
        "info",
    }


def test_info_command_on_bundled_level(capsys) -> None:
    main(["info", str(DEFAULT_LEVEL)])
    output = capsys.readouterr().out
    assert "walls" in output
    assert "checkpoints" in output
