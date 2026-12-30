"""The `crake` command."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        _serve(argv[1:])
        return
    if argv[:1] == ["download"]:
        _download(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="crake", description="An inference engine for tabular foundation models."
    )
    parser.add_argument(
        "--version", action="version", version=f"crake {version('crake')}"
    )
    commands = parser.add_subparsers(metavar="command", required=True)
    commands.add_parser("serve", help="serve models over HTTP")
    commands.add_parser("download", help="fetch the weights of models ahead of time")
    parser.parse_args(argv)


def _serve(argv: Sequence[str]) -> None:
    # Imported here, since it takes a while and `crake --help` does not need it.
    from crake import server

    server.main(argv)


def _download(argv: Sequence[str]) -> None:
    from crake import download

    download.main(argv)
