import sys
from importlib.metadata import version

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from crake import cli, download, models, server
from crake.api import Task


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
    out = capsys.readouterr().out
    assert "serve models over HTTP" in out
    assert "fetch the weights" in out
    with pytest.raises(SystemExit, match="0"):
        cli.main(["serve", "--help"])
    assert "usage: crake serve" in capsys.readouterr().out


def test_version_is_the_packages(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit, match="0"):
        cli.main(["--version"])
    assert capsys.readouterr().out == f"crake {version('crake')}\n"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["sreve"],
        ["serve"],
        ["serve", "nope"],
        ["download"],
        ["download", "nope"],
        ["download", "kumo-tabular-small", "--task", "survival"],
    ],
)
def test_wrong_commands_are_refused(argv: list[str]):
    with pytest.raises(SystemExit, match="2"):
        cli.main(argv)


def test_download_prints_the_files_of_each_model_once(monkeypatch, capsys):
    def fetch(name: str, task: Task | None) -> list[str]:
        return [f"/{name}/{task}/a", f"/{name}/{task}/b"]

    monkeypatch.setattr(models, "download", fetch)
    cli.main(["download", "tabicl-v2", "tabdpt-1.3", "tabicl-v2"])
    assert capsys.readouterr().out.split() == [
        "/tabicl-v2/None/a",
        "/tabicl-v2/None/b",
        "/tabdpt-1.3/None/a",
        "/tabdpt-1.3/None/b",
    ]
    cli.main(["download", "kumo-tabular-small", "--task", "regression"])
    assert "/kumo-tabular-small/regression/a" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("error", "code"),
    [(LocalEntryNotFoundError("a long story"), 1), (KeyboardInterrupt(), 130)],
)
def test_a_failed_download_has_an_exit_code(monkeypatch, capsys, error, code):
    def fail(*_: object) -> None:
        raise error

    monkeypatch.setattr(models, "download", fail)
    with pytest.raises(SystemExit) as stopped:
        download.main(["tabicl-v2"])
    assert stopped.value.code == code
    out, err = capsys.readouterr()
    assert not out
    assert ("the weights of tabicl-v2 are not on this machine" in err) == (code == 1)
