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
    parser = argparse.ArgumentParser(
        prog="crake", description="An inference engine for tabular foundation models."
    )
    parser.add_argument(
        "--version", action="version", version=f"crake {version('crake')}"
    )
    commands = parser.add_subparsers(metavar="command", required=True)
    commands.add_parser("serve", help="serve models over HTTP")
    parser.parse_args(argv)


def _serve(argv: Sequence[str]) -> None:
    # Imported here, since it takes a while and `crake --help` does not need it.
    from crake import server

    server.main(argv)
