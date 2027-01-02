# Benchmark

Compares the speed, memory and answers of implementations of the same tabular foundation models on CPU, with XGBoost and LightGBM beside them for reference. hyperfine 2 starts each one in a fresh process, which runs every scenario once.

```bash
uv run bench/benchmark.py --impls crake,sdm --models kumo-tabular-small  # start here
uv run bench/benchmark.py                                        # every default model and implementation
uv run bench/benchmark.py --impls xgboost,lightgbm                # the boosted trees alone
uv run bench/benchmark.py --cases adult:2000 synth100:500 --runs 5 --threads 4
uv run bench/benchmark.py --runs 1 --budget 0.2                  # does it work at all?
```

The default run takes roughly 12 minutes, a rough estimate from runs on a busy machine; the first command takes about a minute. Most of it is TabICL fitting five contexts per process, and TabDPT running its whole context at every predict. For a quicker look, choose fewer models or `--runs 1`.

It needs `hyperfine` 2 and `uv`, and LightGBM needs OpenMP on a Mac (`brew install libomp`). Keep the machine idle while it runs: implementations take turns, so background load hits some and not others.

| Model | Estimators | Implementations, the authors' own first |
| --- | ---: | --- |
| `kumo-tabular-small` (also `-medium` and `-large`, not run by default) | 1 | `sdm`, `crake` |
| `tabicl-v2` | 8 | `tabicl`, `sdm`, `tabctx`, `crake` |
| `tabdpt-1.3` | 1 | `tabdpt`, `tabctx`, `crake` |
| `xgboost`, `xgboost-shallow`, `xgboost-tuned` | | `xgboost` |
| `lightgbm`, `lightgbm-shallow`, `lightgbm-tuned` | | `lightgbm` |

TabICL runs 8 estimators because tabctx can't run it with another number. Each implementation is a uv project under `impls/`, all with the same numpy, and all but the trees with the same torch. The benchmark runs `uv sync` on each first and reinstalls `crake` from this repository.

| Option | Default | |
| --- | --- | --- |
| `--cases` | `adult:1000` | `dataset:rows`; the dataset is `adult`, `bank` or `synth<features>` with at least 4 features, the rows are those of each context |
| `--large` | off | Also runs `adult:10000` (see below) |
| `--runs` | 3 | Processes per implementation |
| `--threads` | 2 | Threads of one torch or BLAS operation, and settings that a search for the trees tries at a time |
| `--budget` | 0.5 | Seconds each repeated measurement goes on for, after a minimum of 3 or 4 calls |

Slow implementations are bound by those minimums, so a smaller budget doesn't shorten their runs much.

**The boosted trees** come in three variants, all with a fixed seed:

- `xgboost` and `lightgbm` have their libraries' default settings and 100 trees.
- The `-shallow` ones have depth 3, a learning rate of 0.1 and 100 trees: the defaults of scikit-learn's gradient boosting, for tables on which the libraries' own overfit.
- The `-tuned` ones try 20 settings in every fit: the defaults and 19 random draws of the learning rate, tree size, sampling and regularisation. Each is cross-validated in 5 folds with early stopping, up to 1,000 trees, and `--threads` settings are tried at a time. The best is trained again on the whole context. The search is part of the fit time.

**The large case** has four contexts of 10,000 rows. A TabICL context with 8 estimators takes about 4.4 GB there (scaled up from 1,000 rows) and each process holds five, while `tabdpt` and `tabctx` run all 10,000 rows again at every predict. So with 10,000 rows or more these run only if `--models` names their model. To run the large case alone:

```bash
uv run bench/benchmark.py --cases adult:10000 --runs 1
```

## Results

`out/summary.md` and `out/summary.json` hold the last run only, and are rewritten after each model, so a run that fails or is stopped keeps the models it finished. The JSON also has the load time, every p50 and p99, and the number of samples behind them. `out/<case>-<model>-<impl>.jsonl` has the raw timings, one line per process, and the `.npz` beside it the answers. When a run fails, the `.log` of its case and model has the output.

There are four contexts of `rows` rows each, and 1,000 other rows to predict.

Each case starts with a table of every model, then has one table per foundation model with the columns below. "Gap ± 95%" is the difference from `xgboost-tuned`, with its 95% interval.

| Column | Meaning |
| --- | --- |
| first fit | Fitting the first context. Median over processes. |
| first predict | The first 1-row predict on it. Shows work that a fit put off. Median over processes. |
| 1 row, 32 rows, 256 rows | Predicts on one context, one after another. |
| 4 contexts | 1-row predicts that go round four fitted contexts. |
| 8 callers | Eight threads predict 1 row each on one context, each sending the next when the last returns. Requests per second is the median over processes. |
| worst during fit | One caller sends 1-row predicts on a fitted context, 1 ms apart, while another thread fits a new one. The slowest predict of each process, then the median over processes. |
| that fit | How long that fit took. An implementation can keep predicts fast by slowing the fit. |
| peak RSS | Of the whole process, by hyperfine: weights, libraries, five full contexts, and final predicts of all 1,000 rows. Median over processes. |
| ROC AUC, log loss | On the 1,000 rows, predicted in one call per context. Mean over the four contexts. |
| max Δp, callers | The largest difference between a probability that one of the eight callers got and the same row's in the final predict. |
| max Δp, *implementation* | The largest difference from its probabilities on the 1,000 rows, over the four contexts. |

**Percentiles** pool the samples of all processes. A percentile is the smallest sample that at least that share of the samples do not exceed, so it always occurred. With fewer than 100 samples a p99 is simply the slowest one, and is marked `*`. A few hundred samples still leave a p99 resting on a handful of calls: raise `--budget` before drawing conclusions from it.

**Warm-up** is left out. Before anything is timed, each process fits 64 rows and predicts one, because tabctx does something similar while it loads and the others do not. The first predict at each size and on each context is not counted either.

## The readme's chart

Kumo-Tabular small with 1 estimator on `adult:2000`, on an Apple M4 Max on 1 January 2027. Medians of 3 processes at 2 and at 10 threads, and each engine gets whichever was faster for it. The time of 1,000 requests is worked out from the requests per second of 8 callers. `sdm` is a library and not a server, so its callers take turns behind a lock. Both give the same ROC AUC and log loss.

```bash
for threads in 2 10; do
  uv run bench/benchmark.py --impls crake,sdm --models kumo-tabular-small --cases adult:2000 --threads $threads
  cp bench/out/summary.json bench/out/readme-$threads.json
done
uv run bench/plot_readme.py bench/out/readme-2.json bench/out/readme-10.json
```

Other table sizes, measured the same way on 28 December 2026, Crake against `sdm`:

| Context rows | Predict one row | Fit | 8 callers, requests per second |
| ---: | ---: | ---: | ---: |
| 500 | 1.2 ms, 6.5 ms (5.5x) | 30 ms, 117 ms (3.9x) | 2,385, 153 (16x) |
| 1,000 | 1.1 ms, 6.8 ms (6.1x) | 56 ms, 202 ms (3.6x) | 2,158, 148 (15x) |
| 2,000 | 1.4 ms, 7.0 ms (5.1x) | 113 ms, 361 ms (3.2x) | 1,944, 135 (14x) |
| 4,000 | 1.8 ms, 8.5 ms (4.8x) | 273 ms, 851 ms (3.1x) | 1,573, 121 (13x) |

## Speed against accuracy

![Speed against accuracy with 1,000 context rows](speed-accuracy-adult-1000.svg)

![Speed against accuracy with 10,000 context rows](speed-accuracy-adult-10000.svg)

Apple M4 Max, 3 processes per point at 1,000 rows and 1 at 10,000. Other work ran on the machine at times. On this table:

- **Trees answer far faster.** One row takes them 0.01 to 0.04 ms, and Crake 3 ms at best.
- **At 1,000 rows, the foundation models are at least as accurate as tuned trees.** Kumo is ahead of tuned XGBoost by more than the test's error, on both metrics. TabICL and TabDPT are ahead by less than it. Kumo and TabDPT fit in Crake in 0.2 to 0.3 s, and tuned trees in 0.7 to 1.2 s.
- **Most of the tuning can be had for free.** The shallow trees fit in 5 to 7 ms and make up 97% of the log loss that default XGBoost loses to the tuned one, and three quarters of the ROC AUC. All three foundation models are still ahead of them by more than the error, TabDPT and TabICL not by much. The default trees fit in about 15 ms, and are clearly worse.
- **At 10,000 rows, Crake has no advantage in fit time.** Kumo fits in 6.4 s and TabDPT in 8.4 s, tuned XGBoost in 5.3 s and tuned LightGBM in 6.3 s. Kumo's lead over tuned XGBoost is within the error in ROC AUC, and barely outside it in log loss (-0.0058 ± 0.0056). TabDPT is behind on both, within the error. So are the shallow trees, which fit in under 30 ms.

```bash
uv run bench/plot.py  # draws out/summary.json, if xgboost-tuned was part of the run
```

What it shows: the time one process needs to fit a table and to answer from it, and how well the answers do on the same 1,000 unseen rows, for this data, size and thread count.

What it does not show:

- **Which model is better in general.** This is one table, a census extract from 1994. Tabular benchmarks use dozens, because the order changes from table to table. It may also have been among the tables that a foundation model was developed on, which nobody here has checked.
- **Small differences.** The interval covers the draw of the 1,000 test rows only. The four contexts share those rows, and their own spread is not in it. An interval that crosses 0 says that the test can't tell the two apart, not that they are equal.
- **That a fast fit is a cheap one.** The fits of `tabdpt` and `tabctx` with TabDPT only store the table. Look at their predicts instead.
- **How good boosted trees can get.** 20 settings is a small search, and benchmarks often try hundreds. Unordered categories are integer codes for them too, though both libraries can handle categories as such. The libraries' defaults were not chosen for 1,000 rows, so hold the foundation models against the other two variants. The shallow one was added after the defaults had done badly on this table. Its values are scikit-learn's, not the result of a search here.
- **What tuning would do for the foundation models.** They run untuned, and TabICL alone has several estimators.
- **The cost over a model's life.** A trained tree model is small, and predicts without its table. A foundation model needs its weights and the context in memory, but not a search for settings. Compare the peak RSS too.
- **Other hardware.** Only the CPU that ran it, with no GPU.

## What is fair and what is not

- The boosted trees have no lock, because their predicts are thread-safe. They are called through their native Python APIs, which skip the checks of the scikit-learn wrappers. The process has no torch, which lowers its peak RSS.
- A fit or predict of the trees runs on one thread, whatever `--threads` says. Only the search uses them all, by trying that many settings at a time, which changes no answer: with 1, 2 and 4 threads a tuned fit takes 1.9, 1.2 and 1.2 s in XGBoost and 1.3, 0.7 and 0.5 s in LightGBM at 1,000 rows, and 10.0, 5.3 and 3.4 s and 11.8, 6.4 and 3.5 s at 10,000. More threads within one fit made fits of `adult` slower on an M4 Max: at 1,000 rows, a default fit takes 13, 28, 31 and 45 ms with 1, 2, 4 and 8 threads in XGBoost, and 15, 83, 137 and 316 ms in LightGBM. At 10,000 rows one was the fastest too. LightGBM's predicts of 256 rows lose by it (1.4 ms, against 0.8 with two), but it crashed when a predict on two threads ran beside a cross-validation on one.
- The libraries (`sdm`, `tabicl`, `tabdpt`) are not servers, and are not safe to call from two threads. Their adapters share the weights between contexts, keep every context fitted and put one lock around everything. So the columns with several callers compare an engine with a library behind a lock, not with another engine; `tabctx` is the only other one.
- That lock does not promise first come, first served, which can worsen the libraries' p99 with 8 callers.
- `tabicl` runs with its context cache on. It is off by default, and would make every predict far slower.
- `tabdpt` has no context cache: its fit does almost nothing, and every predict runs the whole context again. `tabctx` uses the library as it is. "Worst during fit" therefore says nothing about these two.
- `sdm` runs all estimators in one pass (`estimator_batch_size=None`), which isn't its default.
- `tabctx` has its default 5 ms wait for requests to merge, which every predict pays. It was built for GPUs.
- `--threads` limits one operation, not the process. tabctx can predict beside a fit and then uses twice as many.
- `crake` runs TabDPT on its [compiled loops](../native/README.md) if this machine can build them, which needs Rust. Set `CRAKE_NATIVE=0` to measure it on PyTorch.
- `crake` is called through its Python API from other threads. That includes building Arrow tables and crossing to its event loop, but no HTTP.
- Answers can be compared only where the random choices agree. Every TabDPT adapter passes seed 0. `sdm` and `tabicl` draw the random orders of TabICL's estimators differently, so their answers differ (by up to 0.46 on `adult:1000`): hold `crake` against the one it is built on, and compare ROC AUC and log loss with the other.
- All features are numbers, with categories as integer codes, so that everyone reads the same matrix. Handling of real categorical columns is not measured, nor are regression or tables with more than two classes.
