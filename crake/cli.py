"""The `crake` command."""

import argparse
import sys
from collections.abc import Sequence

SERVER_PACKAGES = {"python_multipart", "starlette", "uvicorn"}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        _serve(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="crake", description="An inference engine for tabular foundation models."
    )
    commands = parser.add_subparsers(metavar="command", required=True)
    commands.add_parser("serve", help="serve models over HTTP")
    parser.parse_args(argv)


def _serve(argv: Sequence[str]) -> None:
    # Imported here, because the client's users do not have the server's packages.
    try:
        from crake import server
    except ModuleNotFoundError as e:
        if e.name not in SERVER_PACKAGES:
            raise
        sys.exit('crake serve needs the server extra: pip install "crake[server]"')
    server.main(argv)
