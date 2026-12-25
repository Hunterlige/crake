import sys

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


@pytest.mark.parametrize("argv", [[], ["sreve"], ["serve"], ["serve", "nope"]])
def test_wrong_commands_are_refused(argv: list[str]):
    with pytest.raises(SystemExit, match="2"):
        cli.main(argv)


def test_missing_server_extra(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(sys.modules, "crake.server")
    monkeypatch.delattr("crake.server")
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    with pytest.raises(SystemExit, match=r"crake\[server\]"):
        cli.main(["serve", "tabicl-v2"])
