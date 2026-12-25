[![PyPI](https://img.shields.io/pypi/v/crake?cacheSeconds=3600)](https://pypi.org/project/crake/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Python versions](https://img.shields.io/pypi/pyversions/crake?cacheSeconds=3600)](https://pypi.org/project/crake/)
[![CI](https://github.com/Hunterlige/crake/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Hunterlige/crake/actions/workflows/ci.yml)


# Crake

An inference engine for tabular foundation models, which predict from a table of labeled rows without training on it. Crake processes that table once, keeps the result in memory, and answers later questions from it. It aims to be for these models what vLLM is for language models.

<p align="center">
  <img alt="Bar charts of Kumo-Tabular on a CPU: Crake predicts one row 3.0 to 3.8 times faster than sdm, fits 2.4 to 2.9 times faster, and serves 8 callers 9 to 10 times the requests." src="https://raw.githubusercontent.com/Hunterlige/crake/main/bench/kumo-vs-sdm.png">
</p>

<p align="center">
  <i>Kumo-Tabular small on an Apple M4 Max, against NVIDIA's own library, <code>sdm</code>. <a href="#benchmarks">Details</a>.</i>
</p>

- ⚡️ 3x faster predictions than `sdm`, and 2.4x faster fits or better, with compiled loops on Apple silicon
- 👥 9x the requests of `sdm` with 8 callers, since questions about the same table run as one call
- 🎯 Same answers as the models' own libraries, up to rounding
- 🧩 Six model families: Kumo-Tabular, TabICL, TabDPT, TabPFN, SurvivalPFN and CausalPFN
- 🐍 Installable via `pip`, with a scikit-learn client
- 🌐 HTTP API that follows NVIDIA's NIM

```python
clf = CrakeClassifier()  # talks to a Crake server
clf.fit(X_train, y_train)  # the server processes the table once
clf.predict_proba(X_new)  # sends and computes only the new rows
```

**Why it is fast**

- **The table is processed once.** Each new row reads what the fit kept, and the labeled rows do not run again.
- **Callers share the work.** Questions about the same table that wait at the same time run as one call.
- **A long fit does not block the others.** Predictions run beside it, on their own thread, and between the batches of a large prediction.

It changes the speed, not the answers: they equal those of the libraries the models come from, up to rounding. The tests check this, and each module in `crake/models/` lists its exceptions. TabICL runs on NVIDIA's `sdm`, so it matches `sdm` and not the authors' `tabicl` package, which orders its ensembles differently.

**When not to use it**

- **You ask once per table.** Then nothing is reused, and the model's own library is simpler.
- **You have one caller, and a library that keeps its context itself**, as `sdm` and `tabicl` can. Without the compiled loops, Crake is no faster for that caller ([benchmarks](#benchmarks)).
- **You need a GPU.** Crake runs on CPUs only so far.
- **Your table is very large.** Every labeled row is read again for each prediction, and each model has a [limit](#models).
- **You need something stable.** The API may still change.

## Installation

```bash
pip install "crake[server,client,sdm]"
```

Needs Python 3.13 or later. Each model family has its own extra, listed under [Models](#models); `sdm` is the one for Kumo-Tabular and TabICL.

On an Apple silicon Mac with macOS 15 or later and [Rust](https://rustup.rs), build Crake during the install to get its [compiled loops](native/README.md), for every model except TabPFN:

```bash
pip install --no-binary crake "crake[server,client,sdm]"
```

Everywhere else, models run on PyTorch, with the same answers up to rounding.

## Quickstart

Start a server, and leave it running. The first start downloads the model's weights from Hugging Face. It is ready when it prints `Uvicorn running on http://127.0.0.1:8000`.

```bash
crake serve kumo-tabular-small
```

Then, in another terminal:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from crake import CrakeClassifier, CrakeClient

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

clf = CrakeClassifier(client=CrakeClient("http://127.0.0.1:8000"))
clf.fit(X_train, y_train)  # fits the table once, on the server
print(clf.score(X_test, y_test))
print(clf.predict_proba(X_test[:5]))  # sends five rows and reuses the fit
```

`X` and `y` can be polars, pandas, DuckDB or pyarrow tables too.

The server has no authentication, and listens on localhost only. Before others may use it, put a [gateway](docs/deployment.md#gateway) in front.

## Learn more

| | |
| --- | --- |
| [How the engine works](docs/how-it-works.md) | Fit and predict, merging, fairness, memory |
| [API](API.md) | The Python engine, the scikit-learn client and the HTTP API, which follows NVIDIA's NIM |
| [Deployment](docs/deployment.md) | Sessions, memory, threads, gateways, several replicas |
| [Security](SECURITY.md) | What the server defends against, what it leaves to you, and how to report a problem |
| [Adding a model](docs/adding-a-model.md) | A tiny model from start to finish |

Examples, all on small tables, to run from a clone of this repository:

| | Shows | Needs |
| --- | --- | --- |
| [churn_polars.py](examples/churn_polars.py) | scikit-learn with a polars table that has text and missing values | the server above, and `pip install polars` |
| [quantiles.py](examples/quantiles.py) | a range for each prediction | the server above |
| [sessions.sh](examples/sessions.sh) | HTTP with curl | the server above |
| [survival.py](examples/survival.py) | time until an event, with the engine inside a Python program | the `survivalpfn` extra |
| [toy_model.py](examples/toy_model.py) | a model of your own | nothing more |

## Models

| Model | Tasks | Labeled rows, at most | Features, at most | Extra | License of the weights |
| --- | --- | ---: | ---: | --- | --- |
| `kumo-tabular-small`, `-medium`, `-large` | classification, regression | 60,000 | 500 | `sdm` | [OpenMDW 1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/main/LICENSE) |
| `tabicl-v2` | classification, regression | 100,000 | 2,000 | `sdm` | [BSD 3-Clause](https://huggingface.co/jingang/TabICL) |
| `tabdpt-1.3` | classification, regression | 1,048,576 | 14,892 | `tabdpt` | [Apache 2.0](https://huggingface.co/Layer6/TabDPT) |
| `survivalpfn-v0.1` | survival | 50,000 | 1,000 | `survivalpfn` | [Apache 2.0](https://huggingface.co/shi-ang/SurvivalPFN) |
| `causalpfn-v0` | treatment effect | 4,096 | 99 | `causalpfn` | [Apache 2.0](https://huggingface.co/vdblm/causalpfn) |
| `tabpfn-3.5` | classification, regression | 5,000 | set by its weights | `tabpfn` | [Non-commercial](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) |

These are the limits the server enforces. A table may need more memory than you have long before it reaches them.

TabPFN's weights and its outputs may not be used commercially or in production, and its license forbids offering the model as a hosted service or API, even for free. The weights download only after you accept Prior Labs' terms; without them the server says what to do. On macOS the `tabpfn` extra also needs `brew install libomp`. Crake's TabPFN has only been tested with random weights, never with the released ones.

## Benchmarks

<!-- benchmarks: every benchmark figure of the project is in this section, or in the chart and list at the top. Replace the table's together, from one run of bench/benchmark.py. -->

The chart at the top is newer than the table here. **The table's figures are from before the compiled loops and the new scheduling, and are due to be measured again.** One run on 2026-12-24: Apple M4 Max, macOS 15.7, torch 2.16, 2 threads, tables of 1,000 rows from `adult`, medians over 3 processes. Times are in milliseconds.

| | First fit | 1 row | 256 rows | 8 callers, requests/s | Slowest 1 row during a fit | That fit | Peak memory, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kumo-Tabular small**, 1 estimator | | | | | | | |
| `sdm` | 275 | 6.3 | 71 | 164 | 263 | 258 | 1,237 |
| Crake | 267 | 6.5 | 70 | 356 | 30 | 574 | 1,342 |
| **TabICL v2**, 8 estimators | | | | | | | |
| `tabicl` | 2,050 | 18 | 411 | 58 | 2,021 | 2,004 | 3,889 |
| `sdm` | 1,732 | 23 | 410 | 43 | 1,698 | 1,678 | 4,057 |
| `tabctx` | 2,037 | 24 | 418 | 205 | 56 | 2,315 | 4,011 |
| Crake | 1,602 | 25 | 444 | 110 | 45 | 6,789 | 4,057 |
| **TabDPT 1.3**, 1 estimator | | | | | | | |
| `tabdpt` | 1.2 | 273 | 326 | 4 | 279 | 1.2 | 828 |
| `tabctx` | 1.1 | 282 | 337 | 28 | 285 | 1.2 | 832 |
| Crake | 287 | 4.9 | 68 | 421 | 7.2 | 884 | 1,684 |

- **One caller:** no faster than libraries that keep the context (`sdm`, and `tabicl` with its cache on). TabDPT's library keeps nothing: its fit does almost no work, and every prediction runs the whole table again.
- **Several callers:** the libraries are not servers and run here behind a lock. [tabctx](https://github.com/VectorInstitute/tabctx) is the only other engine compared here, and it serves almost twice as many requests as Crake on TabICL.
- **During a fit:** Crake kept predictions fast by slowing the fit, up to four times. Fits now have their own thread.

**Memory of one fitted context**, with 1,000 rows, 10 numerical features and each model's default estimators: 1,064 MiB for TabDPT, which has 8, and 51 to 78 MiB for Kumo-Tabular small and large, TabICL, SurvivalPFN and CausalPFN, which have 1.

Three runs do not settle differences of a few percent. Not measured: GPUs, x86 processors, larger tables, HTTP. [bench/](bench/README.md) has the method, its limits, and the command to repeat it.

## Develop

[CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the checks and a map of the code.

Crake is under the [Apache License 2.0](LICENSE). Some files are adapted from other projects, which [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists with their licenses.

Crake is an independent project. It is not affiliated with or endorsed by NVIDIA, Prior Labs, vLLM, the PyTorch Foundation or the authors of the models it runs. Their names and trademarks are used only to say what Crake works with.
