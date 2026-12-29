import sys
from importlib.metadata import version

import pytest

from crake import cli, server


def test_serve_passes_its_arguments_on(monkeypatch: pytest.MonkeyPatch):
    seen = []
    monkeypatch.setattr(server, "main", seen.append)
    cli.main(["serve", "tabicl-v2", "--port", "9000"])
    monkeypatch.setattr(sys, "argv", ["crake", "serve", "tabdpt-1.3"])
    cli.main()
    assert seen == [["tabicl-v2", "--port", "9000"], ["tabdpt-1.3"]]


def test_help_names_the_commands(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit, match="0"):
        cli.main(["--help"])
    assert "serve models over HTTP" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="0"):
        cli.main(["serve", "--help"])
    assert "usage: crake serve" in capsys.readouterr().out


def test_version_is_the_packages(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit, match="0"):
        cli.main(["--version"])
    assert capsys.readouterr().out == f"crake {version('crake')}\n"


@pytest.mark.parametrize("argv", [[], ["sreve"], ["serve"], ["serve", "nope"]])
def test_wrong_commands_are_refused(argv: list[str]):
    with pytest.raises(SystemExit, match="2"):
        cli.main(argv)
