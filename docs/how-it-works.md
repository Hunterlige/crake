# How the engine works

This page explains what happens between a request and its answer. The code is in `crake/engine.py`, and `crake/api.py` states what callers are promised.

## Fit and predict

A tabular foundation model is trained once, by its authors, on many tables. To use it on your table you do not train it again. You show it your labeled rows, the **context**, next to the rows you ask about, the **queries**, and it answers in one pass.

In the models Crake serves, the context rows read each other, and each query row reads the context rows. Queries never read other queries, and the context never reads a query. So the work splits in two:

| | Reads | How often | Cost |
| --- | --- | --- | --- |
| **fit** | the context | once per table | for large tables, grows with the square of the context rows, since each reads all of them |
| **predict** | the queries and what the fit kept | once per request | grows with the query rows and with the context rows |

What a fit keeps is each layer's keys and values for the context rows, much like the KV cache of a language model. Nothing is learned, and the weights do not change. A context never grows: every row reads every other, so one more row means a new fit.

The split also makes merging safe. As queries do not read each other, a row gets the same answer alone or among a thousand others, apart from floating-point rounding.

## Two threads

Callers are asyncio tasks, or threads that share a `LocalClient`. They put requests in queues. One thread runs every predict, and another every fit:

```text
callers ──► queries, by context ──► predict thread ──► model ──► answers
callers ──► fits, by namespace ───► fit thread ──────► model ──► contexts
```

At most one predict and one fit run at a time. Each call gets a number of CPU threads that suits its size, its model and the CPU. For a single row with one estimator that is 2 on Apple silicon and up to 8 on x86. A predict beside a fit gets at most half of all threads, and for that single row 1 on Apple silicon and 2 on x86.

### Merging

When the predict thread comes to a context, it takes the queries that wait for it, up to 1,024 rows, and runs them as one call. A lone caller never waits. After a merged call, the next one may wait briefly for the callers that were just answered: at most a quarter of the last call's time, and never more than 20 ms. Only queries of the same context merge.

If a merged call fails, the engine halves it and tries again, until only the query at fault gets the error.

### Fairness

- **Between contexts:** each gets one call, then goes to the back of the line. A request of more than 1,024 rows runs in pieces, and others go in between.
- **Between fits:** namespaces take turns. Within one, fits run in the order they came.
- **Between fits and queries:** they run side by side and share the CPU's cores. The fit takes all of them again shortly after the last predict.

Two limits follow from this. A model call that has started runs to its end. And turns go to contexts, not to tenants: one with ten busy contexts gets ten turns.

## Memory

Fitted contexts share a budget, 4 GiB unless you change it, or on a GPU, with `crake serve`, half of what the weights leave free. There are two kinds:

| | Made by | Leaves memory when |
| --- | --- | --- |
| **Held** | `engine.fit`, `POST /v1/sessions` | its owner closes it, or it is idle for longer than its time to live |
| **Reusable** | `engine.predict`, `POST /v1/predictions` | room is needed: the least recently used goes first |

If held contexts leave no room, a new fit gets an `OverloadedError` (HTTP 503). A held context is never dropped to make room for another caller.

The budget covers fitted contexts only. The weights come on top, and so does what a fit or a predict needs while it runs. The HTTP server [limits requests](../API.md#limits) separately. For Kumo-Tabular, TabICL and TabDPT, the engine knows from the table's shape about how much its context will take, and refuses one that is too large before the fit. For the other models it knows only afterwards.

A context grows with its rows and its estimators. The labeled rows themselves are not kept.

## Tenants

A `namespace` separates tenants. A context can be used only from the namespace that fitted it. One-shot fits are found again by a SHA-256 of the table, and only within the same namespace, because a fast answer would reveal that somebody else had sent the same rows. Without a namespace nothing is reused.

## What it does not do

- Run models other than Kumo-Tabular on a GPU, or one model on several GPUs.
- Merge queries of different contexts into one call.
- Move contexts to disk, or share them between processes.
