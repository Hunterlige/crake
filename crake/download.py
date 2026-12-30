"""`crake download`: fetch the weights of models before they are served."""

import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from crake import models
from crake.api import CrakeError, Task


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="crake download",
        description="Fetch the weights of models, so that serving them needs no network. "
        "Prints the files, and does nothing for those that are here already.",
    )
    parser.add_argument(
        "model",
        nargs="+",
        choices=[*models.MODULES],
        help="a model to fetch, or several: %(choices)s",
        metavar="model",
    )
    parser.add_argument(
        "--task",
        type=Task,
        choices=[Task.CLASSIFICATION, Task.REGRESSION],
        metavar="{classification,regression}",
        help="fetch only the network of Kumo-Tabular that `crake serve` needs with the "
        "same option (default: both)",
    )
    args = parser.parse_args(argv)
    try:
        for name in dict.fromkeys(args.model):
            print(f"Fetching {name}", file=sys.stderr)
            with explained(name):
                files = models.download(name, args.task)
            for file in files:
                print(file, flush=True)
    except CrakeError as e:
        parser.exit(1, f"{parser.prog}: error: {e}\n")
    except KeyboardInterrupt:
        parser.exit(130)  # Not 0, or a script would go on without the weights.


@contextmanager
def explained(name: str) -> Iterator[None]:
    """Turns Hugging Face's errors about the weights of a model into one line."""
    try:
        yield
    except LocalEntryNotFoundError:
        raise CrakeError(
            f"the weights of {name} are not on this machine, and Hugging Face can't be "
            "reached for them. Check the connection, and that HF_HUB_OFFLINE is not set"
        ) from None
    except HfHubHTTPError as e:
        raise CrakeError(
            f"Hugging Face did not give the weights of {name}: {e}"
        ) from None
