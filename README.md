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
  <i>Kumo-Tabular small on an Apple M4 Max, against NVIDIA's own library, <code>sdm</code>. <a href="https://github.com/Hunterlige/crake/blob/main/bench/README.md">Details</a>.</i>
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
print(clf.predict_proba(X_test[:5]).round(3))  # sends five rows and reuses the fit
```

It prints the accuracy, then the probability of each class for five rows. The last digits may differ on your machine:

```text
0.993006993006993
[[1.    0.   ]
 [0.012 0.988]
 [0.    1.   ]
 [0.007 0.993]
 [0.001 0.999]]
```

`X` and `y` can be polars, pandas, DuckDB or pyarrow tables too.

The server has no authentication, and listens on localhost only. Before others may use it, put a [gateway](https://github.com/Hunterlige/crake/blob/main/docs/deployment.md#gateway) in front.

### Without a server

The engine also runs inside a Python program. It is async, takes pyarrow tables, and needs the type of each column:

```python
import asyncio

import pyarrow as pa

from crake import models
from crake.api import ColumnType, ContextSpec, Task
from crake.engine import LocalEngine

customers = pa.table(
    {
        "age": [25, 47, 22, 60],
        "plan": ["free", "pro", None, "pro"],
        "churned": ["yes", "no", "yes", "no"],
    }
)
new = pa.table({"age": [31, 58], "plan": ["free", "pro"]})


async def main():
    engine = LocalEngine([models.load("kumo-tabular-small")])
    spec = ContextSpec(
        model="kumo-tabular-small",
        task=Task.CLASSIFICATION,
        rows=customers,
        target="churned",
        features={"age": ColumnType.NUMERICAL, "plan": ColumnType.CATEGORICAL},
    )
    async with await engine.fit(spec) as context:
        result = await context.predict(new)
    print(result.labels())
    print(result.probabilities.round(3))
    await engine.close()


asyncio.run(main())
```

```text
['yes', 'no']
[[0.211 0.789]
 [0.979 0.021]]
```

The columns of the probabilities follow `result.classes`, here `no` and `yes`. [API.md](https://github.com/Hunterlige/crake/blob/main/API.md#engine-api) has the rest of the engine's API.

## Examples

All on small tables, to run from a clone of this repository:

| | Shows | Needs |
| --- | --- | --- |
| [churn_polars.py](https://github.com/Hunterlige/crake/blob/main/examples/churn_polars.py) | scikit-learn with a polars table that has text and missing values | the server above, and `pip install polars` |
| [quantiles.py](https://github.com/Hunterlige/crake/blob/main/examples/quantiles.py) | a range for each prediction | the server above |
| [sessions.sh](https://github.com/Hunterlige/crake/blob/main/examples/sessions.sh) | HTTP with curl | the server above |
| [survival.py](https://github.com/Hunterlige/crake/blob/main/examples/survival.py) | time until an event, with the engine inside a Python program | nothing more |
| [toy_model.py](https://github.com/Hunterlige/crake/blob/main/examples/toy_model.py) | a model of your own | nothing more |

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

## License

Crake is under the [Apache License 2.0](https://github.com/Hunterlige/crake/blob/main/LICENSE). Some files are adapted from other projects, which [THIRD_PARTY_NOTICES.md](https://github.com/Hunterlige/crake/blob/main/THIRD_PARTY_NOTICES.md) lists with their licenses.

Crake is an independent project. It is not affiliated with or endorsed by NVIDIA, Prior Labs, vLLM, the PyTorch Foundation or the authors of the models it runs. Their names and trademarks are used only to say what Crake works with.
