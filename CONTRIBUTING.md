# Contributing

Bug reports, fixes and new models are welcome. For anything large, open an issue first, so that we can agree on the approach.

Report bugs and ideas in the [issue tracker](https://github.com/Hunterlige/crake/issues).

Report security problems privately, as [SECURITY.md](SECURITY.md) says.

## Set up

You need Python 3.13 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras
```

This installs the packages of every model, but downloads no weights. `--no-sync` below runs the commands in that environment as it is.

## Before you send a change

```bash
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync pyright
uv run --no-sync pytest -m "not weights"
```

If you changed a model, also run `uv run --no-sync pytest -m weights`. It downloads the released weights, except TabPFN's: that test is skipped unless you have accepted Prior Labs' terms and have the weights.

## What we look for

- **Correct answers first.** A model answers as the library it comes from does, and a row's answer does not depend on the rows it is batched with. A change that affects answers needs a test that would have caught it.
- **Speed claims with numbers.** Give the command, the machine, and the result before and after. [bench/](bench/README.md) explains how to compare fairly.
- **Small changes.** One topic each, no unrelated edits, and no options that nobody needs yet.
- **Clear code.** Typed and short. Comments explain what the code cannot. Tests and private functions have no docstrings.
- **Docs in plain words** that claim only what was measured or can be checked. Benchmark figures go in the README only.

## Where things are

| Path | What it holds |
| --- | --- |
| `crake/api.py` | What callers may ask for and what they are promised |
| `crake/engine.py` | Queues, merging, fairness and memory |
| `crake/backend.py`, `crake/models/` | What a model provides, and the models |
| `crake/server.py`, `crake/cli.py` | The HTTP API, and the command that starts it |
| `crake/client.py`, `crake/estimators.py` | The Python client and the scikit-learn estimators |
| `docs/` | [How the engine works](docs/how-it-works.md), [adding a model](docs/adding-a-model.md), [deployment](docs/deployment.md) |

## License

Contributions are licensed under the [Apache License 2.0](LICENSE), like the project. Do not copy code or weights whose license does not allow that. Say where adapted code comes from, in the file and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
