# Crake API

Two layers. The **engine API** (`crake/api.py`) is Python. The **HTTP API** is a thin translation onto it, in the shape of NVIDIA's NIM. The **scikit-learn client** uses the HTTP API, or the engine in its own process.

Scope: classification, regression, survival and treatment effects over one table. Relational and forecasting models need other inputs and are left out. The [README](README.md) lists the models.

## Without a server

`LocalClient` runs models in your process, and each call waits for its answer:

```python
import pyarrow as pa

from crake import LocalClient
from crake.api import ColumnType, ContextSpec, Task

labeled = pa.table({"age": [25, 47, 22, 60], "churned": ["yes", "no", "yes", "no"]})
spec = ContextSpec(
    model="kumo-tabular-small",
    task=Task.CLASSIFICATION,
    rows=labeled,
    target="churned",
    features={"age": ColumnType.NUMERICAL},
)

with LocalClient() as client:
    context = client.fit(spec)
    result = context.predict(pa.table({"age": [31]}))
    print(result.labels(), result.probabilities)
```

`AsyncLocalClient` is the same for asyncio:

```python
async with AsyncLocalClient() as client:
    context = await client.fit(spec)
    result = await context.predict(pa.table({"age": [31]}))
```

- **Which one:** a call of `LocalClient` in a coroutine holds up the event loop until its answer is there, which for a large fit can take minutes. `AsyncLocalClient` loads and runs models in other threads. Neither makes fits parallel: a client runs one at a time.
- **Loading:** a model is loaded when it is first used, and stays until the client is closed. `client.load(name)` does it ahead of time. Each client loads its own, so make one and share it: threads, estimators and their clones can all use it. Worker processes, such as joblib's, each load their own.
- **Contexts** share 4 GiB unless `max_bytes` says otherwise. One is released when it is closed or garbage collected.
- **Models of your own:** `LocalClient(backends=[...])`.

## Engine API

The clients above run on this. Use it to hold several tenants apart, or to let contexts expire.

```python
import asyncio

import pyarrow as pa

from crake import models
from crake.api import ColumnType, ContextSpec, Task
from crake.engine import LocalEngine

labeled = pa.table(
    {
        "age": [25, 47, 22, 60],
        "plan": ["free", "pro", None, "pro"],
        "churned": ["yes", "no", "yes", "no"],
    }
)
queries = pa.table({"age": [31], "plan": ["pro"]})


async def main():
    spec = ContextSpec(
        model="kumo-tabular-small",
        task=Task.CLASSIFICATION,
        rows=labeled,
        target="churned",
        features={"age": ColumnType.NUMERICAL, "plan": ColumnType.CATEGORICAL},
        num_estimators=16,
    )

    async with LocalEngine([models.load("kumo-tabular-small")]) as engine:
        async with await engine.fit(spec, namespace="org_1") as context:
            result = await context.predict(queries)
            print(result.labels(), result.probabilities)

        # One call, no handle.
        result = await engine.predict(spec, queries, namespace="org_1")
        print(result.labels())


asyncio.run(main())
```

`models.load("kumo-tabular-small", device="cuda")` puts the model on an [NVIDIA GPU](docs/deployment.md#gpu), with its contexts. Then give the engine a `max_bytes` that suits the GPU; its default is 4 GiB.

| Task | `ContextSpec` also needs | Result |
| --- | --- | --- |
| `CLASSIFICATION` | | `probabilities`, `labels()` |
| `REGRESSION` | | `mean()`, `quantiles(levels)`: the nearest of the model's levels, not interpolated |
| `SURVIVAL` | `event`: 1 where the event happened at the target time, 0 where the row was still event-free | a histogram over time; `crake.survival` reads medians, quantiles, survival and restricted means off it |
| `TREATMENT_EFFECT` | `treatment`: 1 for treated rows, 0 for the others | `treated`, `untreated`, `effect()` |

Survival answers that depend on a time after the context's longest one are NaN: no row was followed that long.

| Decision | Why |
| --- | --- |
| `fit` returns a `Context`; the model holds no state | In `sdm` a model holds one fit and the next replaces it. An engine holds many. |
| Two lifetimes: a `fit` context lives until closed or idle past its ttl; a one-shot `predict` may leave a fit behind that can be dropped at any time | Callers who hold a handle never lose it to other callers. When memory runs out, `fit` raises `OverloadedError` instead. |
| Once an engine has stopped, every call raises `EngineClosedError` | Unlike an overload, waiting does not help. |
| Callers cannot set batch size, precision, device or cache placement | These are the engine's to choose. |
| A row's answer does not depend on what it was batched with, beyond rounding | Otherwise merging callers changes their results. This rules out sdm's `fp8` backend, which scales per query batch; `fp8_query_scale` is the candidate. |
| Column types are required | A type guessed from one query row can differ from the context's. |
| Fits take turns between namespaces, and run in the order they came within one | One tenant's queue does not hold up the others'. A fit that has started still runs to its end. |
| A request for more than 1,024 rows, or 4,096 on a GPU, is cut into batches, and other contexts are served between them. More than 16,384 rows are refused | A long predict would block everyone. A regression answers each row with 8 KB, so a small request could take gigabytes. |
| `namespace` isolates tenants, for one-shot reuse as well as handles | A fast answer would reveal that another tenant sent the same rows. |
| No "add rows to a context" | Every row attends to every other, so it would be a full refit. |
| Async, but for `LocalClient` | Batching needs many calls waiting at once. Those may also come from several threads that share a `LocalClient`. |

## scikit-learn client

```python
from crake import CrakeClassifier, CrakeClient

clf = CrakeClassifier(client=CrakeClient("http://127.0.0.1:8000"))
clf.fit(X_train, y_train)  # fits the table once, on the server
clf.predict_proba(X_test)  # sends only the new rows
```

Without a server, give it a `LocalClient` instead:

```python
clf = CrakeClassifier(client=LocalClient())
```

`CrakeRegressor` adds `predict_quantiles`. Both work in pipelines and cross-validation, and take text, categories and missing values as they are. Tables may come from polars, pandas, DuckDB, pyarrow or any library with Arrow's PyCapsule interface, and none of them but pyarrow has to be installed. A polars `LazyFrame` has to be collected first. The engine API takes the same tables, but no arrays. Survival and treatment effects have no estimator yet.

- **Model:** the server's first model unless `model=` names one. For a `LocalClient` that is `kumo-tabular-small`.
- **Address and key:** `CRAKE_BASE_URL` and `CRAKE_API_KEY`, unless given to the client. The key is never saved with an estimator.
- **Saving:** a pickled estimator holds its training rows, not the weights. With a `LocalClient`, all that one process unpickles share the weights.
- **Lifetime:** the server's copy is deleted with the estimator. If the server drops it earlier, the next predict fits it again from the training rows the estimator keeps.
- **Not read:** dates and infinite values are refused. Dates stored as text are read as categories, which rarely helps: convert them to numbers, such as year, month and weekday.
- **Large queries** are sent in parts of at most 8,192 rows, and fewer for many classes or quantiles.

## HTTP API

```bash
crake serve kumo-tabular-small survivalpfn-v0.1
```

It loads the models and then listens on 127.0.0.1:8000. `--help` lists the options: address, threads, tenant header, allowed hosts, and the limits on a request body (128 MiB), on the estimated memory of all requests together (2 GiB) and on the memory of fitted contexts (4 GiB).

| Method and path | Engine call |
| --- | --- |
| `POST /v1/predictions` | `engine.predict` |
| `POST /v1/sessions` | `engine.fit` |
| `POST /v1/sessions/{session_id}/predictions` | `engine.context(id).predict` |
| `DELETE /v1/sessions/{session_id}` | `context.close`; answers 204 even if it is already gone |
| `GET /v1/models` | `engine.models` |
| `GET /v1/health/live`, `GET /v1/health/ready` | `engine.is_running`; 503 once the engine has stopped, and then only a restart helps |

A session that is idle for an hour expires.

**For low latency,** use a session. A one-shot request carries the whole context, and although its fit is reused, the server must read the table again each time: with 1,000 rows of 100 features as `arrays` that takes longer than the smallest model needs for one row. `--threads` need not be lowered for it: a small predict uses few threads whatever the limit, and predicts beside a fit get at most half of them, the fit the rest. Each of the two uses at least one, so `--threads 1` can keep two cores busy.

### Bodies

| Field | One-shot | Create session | Session predict |
| --- | :---: | :---: | :---: |
| `model`, `task`, `schema`, `context` | yes | yes | |
| `predict` | yes | | yes |
| `output` | optional | | optional |
| `inference` | optional | optional, **extension** | optional |
| `metadata` | optional | optional | optional |

A field left blank here is refused, not ignored, and so is any field inside them that the server does not know. Only `metadata` may hold anything. Field shapes are NVIDIA's `PredictionRequest`:

```json
{
  "model": "kumo-tabular",
  "task": {"kind": "classification", "target": {"column_name": "churned"}},
  "schema": {"instance_table": {"columns": {
    "age": {"dtype": "int64"}, "plan": {"dtype": "string"}, "churned": {"dtype": "string"}
  }}},
  "context": {"instance_table": {
    "format": "arrays",
    "columns": ["age", "plan", "churned"],
    "rows": [[25, "free", "yes"], [47, "pro", "no"], [22, null, "yes"]]
  }},
  "predict": {"instance_table": {"format": "arrays", "columns": ["age", "plan"], "rows": [[31, "pro"]]}},
  "output": {"fields": ["prediction", "probabilities"]}
}
```

Save it as `request.json` and send it:

```bash
curl http://127.0.0.1:8000/v1/predictions -H 'Content-Type: application/json' -d @request.json
```

[examples/sessions.sh](examples/sessions.sh) does the same with a session.

- **Model:** `kumo-tabular` without a size is the first Kumo-Tabular model the server was started with.
- **Create session** answers `{"session_id": "...", "model": "..."}`.
- **`metadata.request_id`**, of up to 1,000 characters, comes back as the answer's `id`.

### Tasks and `output`

| `task.kind` | Also in `task` | `prediction` | Other `output.fields` |
| --- | --- | --- | --- |
| `classification`, `binary_classification`, `multiclass_classification` | | the class | `probabilities` |
| `regression` | | the mean, or the median with `"prediction_statistic": "median"` | `quantiles`, at `quantile_levels` (default 0.1 to 0.9) |
| `survival`, **extension** | `"event": {"column_name": ...}` | the median time | `survival_probabilities`: the chance of an event later than each of `survival_times`, which it needs |
| `treatment_effect`, **extension** | `"treatment": {"column_name": ...}` | treated minus untreated | `outcomes`: `untreated` and `treated` |

- `output.fields` defaults to `["prediction"]`. `output` selects from the engine's result, so it never causes a refit.
- The keys of `quantiles` and `survival_probabilities` are the requested numbers with up to 15 significant digits (Python's `format(x, ".15g")`), as in NVIDIA's runtime.
- A survival answer is `null` where it depends on a time after the context's longest one, which is in `metadata.max_observed_time`.
- `metadata.timing_seconds` holds `queued`, `fit` (0 when a fit was reused) and `predict`.

### Tables

| `format` | Other fields |
| --- | --- |
| `arrays` | `columns` and `rows`, as above |
| `arrow_ipc` | `"transport": "base64"` and `data` |
| `arrow_ipc` | `"transport": "multipart"` and `part`, the name of a part of a `multipart/form-data` body whose part `request` holds the JSON |

- **`dtype`** is required for every column: `bool`, `string`, `int8` to `int64`, `uint8` to `uint64`, `float32` or `float64`. `timestamp[us]` and `stringlist` columns are accepted but are not features. Arrow decimals are declared as `float64`, and categories as `string`.
- **Column types** come from `stype`, else from `dtype`: numbers are numerical, strings and booleans categorical. Primary keys, which name each column once, are not features; a row's key comes back as its `id`.
- **Missing values** are `null`. A number that is infinite, or too large for its type, is refused. Context rows with a missing target are dropped.
- **Arrow** may be a stream or a file, uncompressed and without delta dictionaries. Columns that are read must hold numbers, booleans, decimals, strings, large strings, timestamps or nulls, or dictionaries of these; `string_view`, binary and nested types are refused. Each table must also fit the body limit once decoded, with at least one byte per cell.
- `object_uri` is refused: the server would fetch addresses that callers choose.

### Limits

- JSON may hold about 16 million values. Send larger tables as Arrow.
- An answer may take up to 128 MiB, estimated before the model runs. Many quantiles, long class names or long keys reach it with fewer rows.
- A body must arrive, and an answer be read, at 100 KB/s or more on average after the first 30 seconds.
- A multipart body may have 16 parts.

[SECURITY.md](SECURITY.md) says what else is limited, and what is not.

### `inference`

`{"num_estimators": 16, "seed": 0}`. There can be 1 to 128 estimators. They are fixed when a context is fitted, but NVIDIA's client sends `inference` only when it predicts. So create-session accepts it too, and a session predict that asks for a different value from the fitted one gets a 422 rather than a silently different answer.

### Tenants

`--namespace-header` names the header that holds the namespace. The server trusts it, so only an authenticated gateway may reach the server. Without the header, one-shot fits are not reused.

### Web pages

Without authentication, any page open in a browser on the same machine could use the server. So it answers 403 to a request

- whose `Origin` is another address than its `Host`. A gateway for browser apps has to remove `Origin`;
- whose `Host` is not a local name, while the server listens on a local address. `--allowed-host` adds names, such as the gateway's. On other addresses any `Host` is accepted unless `--allowed-host` is given.

### Errors

`application/problem+json` with `type`, `status`, `title`, `detail` and `code`. The body also repeats `detail` as `message`, the field in NVIDIA's hosted API reference.

| Error | Status | `code` |
| --- | ---: | --- |
| `InvalidRequestError` | 422 | `INVALID_REQUEST` |
| `TooLargeError`, also for the body and the answer | 422 | `UNSUPPORTED_SHAPE` |
| `ModelNotFoundError` | 404 | `MODEL_NOT_FOUND` |
| `ContextNotFoundError` | 404 | `SESSION_NOT_FOUND` |
| `OverloadedError`, also when requests take too much memory together | 503 with `Retry-After: 1`, which is not an estimate | `OVERLOADED` |
| `EngineClosedError` | 503 | `ENGINE_CLOSED` |
| A web page's request | 403 | `FORBIDDEN` |
| Unknown path, wrong method | 404, 405 | `NOT_FOUND`, `METHOD_NOT_ALLOWED` |
| A body that arrives too slowly | 408 | `REQUEST_TIMEOUT` |
| Anything unexpected | 500 | `INTERNAL` |

On a session 404, NVIDIA's client can create the session again and retry once, so expiry is recoverable. Sessions live in one process, so several replicas need [sticky routing](docs/deployment.md#several-replicas).

## Open

1. **Memory.** For Kumo-Tabular, TabICL, TabDPT and TabPFN, a context that can't fit into the memory for contexts is refused before its fit. The other models' sizes are known only once a fit has run. What a fit needs besides, while it runs, has no limit: for Kumo-Tabular with hundreds of features it can be several times the context. The HTTP server limits what all requests need together, by an estimate; the engine API does not.
2. **NIM details not published.** NVIDIA's public reference covers only `/v1/predictions` for Kumo Tabular. The session bodies are read from what its client sends and accepts (`structured-data-models-client` at `8a14594`). The member names of `arrow_ipc` (`transport`, `data`, `part`, and the part `request`) are our guess. Nothing has been run against a NIM.
3. **Default `num_estimators`.** It is the default of the library each model's answers match, so models differ: 1 for Kumo-Tabular and TabICL, from `sdm`, 8 for TabDPT and TabPFN. The authors' own `tabicl` package uses 8 for TabICL.
4. **Unordered categories.** Models get them as ordinal codes. SurvivalPFN's authors one-hot encode them in their benchmark; how much that matters here has not been measured.
