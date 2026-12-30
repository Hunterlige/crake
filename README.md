[![PyPI](https://img.shields.io/pypi/v/crake?cacheSeconds=3600)](https://pypi.org/project/crake/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](https://github.com/Hunterlige/crake/blob/main/LICENSE)
[![Python versions](https://img.shields.io/pypi/pyversions/crake?cacheSeconds=3600)](https://pypi.org/project/crake/)
[![CI](https://github.com/Hunterlige/crake/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Hunterlige/crake/actions/workflows/ci.yml)


# Crake

A fast inference engine for tabular foundation models, which predict from a table of labeled rows without training on it.

<p align="center">
  <img alt="Bar charts of Kumo-Tabular on a CPU: Crake predicts one row 4.8 to 6.1 times faster than sdm, fits 3.1 to 3.9 times faster, and serves 8 callers 13 to 16 times the requests." src="https://raw.githubusercontent.com/Hunterlige/crake/main/bench/kumo-vs-sdm.png">
</p>

<p align="center">
  <i>Kumo-Tabular small on an Apple M4 Max, against NVIDIA's own library, <code>sdm</code>. <a href="https://github.com/Hunterlige/crake#benchmarks">Details</a>.</i>
</p>

- ⚡️ About 5x faster predictions than `sdm`
- 👥 About 14x the requests of `sdm` with 8 callers
- 🎯 Same answers as the libraries the models run on, up to rounding
- 🧩 Six model families: Kumo-Tabular, TabICL, TabDPT, TabPFN, SurvivalPFN and CausalPFN
- 🐍 Installable via `pip`, with a scikit-learn client
- 🌐 HTTP API that follows NVIDIA's NIM

## Installation

```bash
pip install crake
```

## Quickstart

Start a server, and leave it running. The first start downloads the model's weights from Hugging Face; `crake download kumo-tabular-small` fetches them ahead of time.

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

The server has no authentication, and listens on localhost only. Before others may use it, put a [gateway](https://github.com/Hunterlige/crake/blob/main/docs/deployment.md#gateway) in front.

## Models

| Model | Predicts | Largest table | License of the weights | Extra install |
| --- | --- | --- | --- | --- |
| `kumo-tabular-small`<br>`kumo-tabular-medium`<br>`kumo-tabular-large` | classes, numbers | 60,000 rows × 500 features | [OpenMDW 1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/main/LICENSE) | |
| `tabicl-v2` | classes, numbers | 100,000 rows × 2,000 features | [BSD 3-Clause](https://huggingface.co/jingang/TabICL) | |
| `tabdpt-1.3` | classes, numbers | 1,048,576 rows × 14,892 features | [Apache 2.0](https://huggingface.co/Layer6/TabDPT) | |
| `tabpfn-3.5` | classes, numbers | 5,000 rows, features set by its weights | [Non-commercial](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) | `pip install "crake[tabpfn]"` |
| `survivalpfn-v0.1` | time until an event | 50,000 rows × 1,000 features | [Apache 2.0](https://huggingface.co/shi-ang/SurvivalPFN) | |
| `causalpfn-v0` | effect of a treatment | 4,096 rows × 99 features | [Apache 2.0](https://huggingface.co/vdblm/causalpfn) | |

The server enforces these limits on labeled rows and features, but a table may need more memory than you have long before it reaches them.

## Learn more

| | |
| --- | --- |
| [How the engine works](https://github.com/Hunterlige/crake/blob/main/docs/how-it-works.md) | Fit and predict, merging, fairness, memory |
| [API](https://github.com/Hunterlige/crake/blob/main/API.md) | The Python engine, the scikit-learn client and the HTTP API, which follows NVIDIA's NIM |
| [Deployment](https://github.com/Hunterlige/crake/blob/main/docs/deployment.md) | Sessions, memory, threads, gateways, several replicas |
| [Security](https://github.com/Hunterlige/crake/blob/main/SECURITY.md) | What the server defends against, what it leaves to you, and how to report a problem |
| [Adding a model](https://github.com/Hunterlige/crake/blob/main/docs/adding-a-model.md) | A tiny model from start to finish |

Examples, all on small tables, to run from a clone of this repository:

| | Shows | Needs |
| --- | --- | --- |
| [churn_polars.py](https://github.com/Hunterlige/crake/blob/main/examples/churn_polars.py) | scikit-learn with a polars table that has text and missing values | the server above, and `pip install polars` |
| [quantiles.py](https://github.com/Hunterlige/crake/blob/main/examples/quantiles.py) | a range for each prediction | the server above |
| [sessions.sh](https://github.com/Hunterlige/crake/blob/main/examples/sessions.sh) | HTTP with curl | the server above |
| [survival.py](https://github.com/Hunterlige/crake/blob/main/examples/survival.py) | time until an event, with the engine inside a Python program | nothing more |
| [toy_model.py](https://github.com/Hunterlige/crake/blob/main/examples/toy_model.py) | a model of your own | nothing more |

## Benchmarks

<!-- benchmarks: every benchmark figure of the project is in this section, or in the chart and list at the top. Replace the table's together, from one run of bench/benchmark.py. -->

One run on 2026-12-28: Apple M4 Max, macOS 15.7, torch 2.16, 2 threads, tables of 1,000 rows from `adult`, medians over 3 processes. Times are in milliseconds.

| | First fit | 1 row | 256 rows | 8 callers, requests/s | Slowest 1 row during a fit | That fit | Peak memory, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kumo-Tabular small**, 1 estimator | | | | | | | |
| `sdm` | 292 | 6.4 | 74 | 152 | 292 | 286 | 1,263 |
| Crake | 132 | 1.4 | 22 | 2,173 | 1.8 | 192 | 900 |
| **TabICL v2**, 8 estimators | | | | | | | |
| `tabicl` | 2,257 | 21 | 452 | 49 | 2,244 | 2,223 | 3,951 |
| `sdm` | 1,847 | 24 | 455 | 39 | 1,864 | 1,842 | 4,171 |
| `tabctx` | 2,312 | 27 | 464 | 186 | 60 | 2,481 | 3,839 |
| Crake | 883 | 4.3 | 168 | 787 | 7.8 | 1,753 | 3,045 |
| **TabDPT 1.3**, 1 estimator | | | | | | | |
| `tabdpt` | 1.3 | 305 | 357 | 3.2 | 314 | 1.6 | 867 |
| `tabctx` | 1.3 | 300 | 356 | 26 | 300 | 1.5 | 864 |
| Crake | 206 | 3.0 | 32 | 1,110 | 4.3 | 340 | 1,590 |

- **One caller:** faster than the libraries that keep the context (`sdm`, and `tabicl` with its cache on), in fits and in predictions. TabDPT's library keeps nothing: its fit does almost no work, and every prediction runs the whole table again.
- **Several callers:** the libraries are not servers and run here behind a lock. [tabctx](https://github.com/VectorInstitute/tabctx) is the only other engine compared here. Crake serves about four times its requests on TabICL.
- **During a fit:** Crake keeps predictions fast by slowing the fit, up to two times.

**Memory of one fitted context**, with 1,000 rows, 10 numerical features and each model's default estimators: 1,064 MiB for TabDPT, which has 8, and 51 to 59 MiB for Kumo-Tabular small and large, TabICL, SurvivalPFN and CausalPFN, which have 1.

Three runs do not settle differences of a few percent. Not measured: GPUs, x86 processors, larger tables, HTTP. [bench/](https://github.com/Hunterlige/crake/blob/main/bench/README.md) has the method, its limits, and the command to repeat it.

## License

Crake is under the [Apache License 2.0](https://github.com/Hunterlige/crake/blob/main/LICENSE). Some files are adapted from other projects, which [THIRD_PARTY_NOTICES.md](https://github.com/Hunterlige/crake/blob/main/THIRD_PARTY_NOTICES.md) lists with their licenses.

Crake is an independent project. It is not affiliated with or endorsed by NVIDIA, Prior Labs, vLLM, the PyTorch Foundation or the authors of the models it runs. Their names and trademarks are used only to say what Crake works with.
