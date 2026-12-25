import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import benchmark
import datasets
import numpy as np
import plot
import pytest
from adapters import crake as adapter
from adapters.trees import CANDIDATES, DEFAULT_ROUNDS, BoostedTrees
from sklearn.metrics import roc_auc_score

from crake.api import ModelInfo, Task

TIMINGS = (
    "load",
    "fit_first",
    "predict_first",
    "predict_1",
    "predict_32",
    "predict_256",
    "fit_later",
    "predict_tenants",
    "predict_shared",
    "shared_rps",
    "shared_difference",
    "fit_mixed",
    "predict_mixed",
)


class BigContexts:
    """Fits nothing, but says that each context takes 2 GiB."""

    info = ModelInfo(
        id="big",
        tasks=frozenset({Task.CLASSIFICATION}),
        default_num_estimators=1,
        max_context_rows=10,
        max_features=10,
    )

    def fit(self, spec, checkpoint):
        return SimpleNamespace(nbytes=2 << 30)


def test_our_engine_holds_as_many_contexts_as_the_others(monkeypatch):
    monkeypatch.setattr(adapter, "load_backend", lambda model: BigContexts())
    engine = adapter.load("big", rows=2, estimators=1)
    for key in range(6):
        engine.fit(key, np.eye(2), np.array(["a", "b"]))


def test_a_failure_keeps_the_results_of_the_models_before_it(monkeypatch, tmp_path):
    data = tmp_path / "data.npz"
    np.savez(data, y_test=np.array(["a", "b"] * 2))
    out = tmp_path / "out"

    def hyperfine(name, model, impls, data, args):
        if model == "tabicl-v2":
            sys.exit("hyperfine failed")
        for impl in impls:
            line = json.dumps({key: [0.5] for key in TIMINGS})
            Path(out / f"{name}-{impl}.jsonl").write_text(line)
            np.savez(
                out / f"{name}-{impl}.npz",
                classes=np.array(["a", "b"]),
                probabilities=np.array([[[0.75, 0.25], [0.5, 0.5]] * 2] * 4),
            )
        return dict.fromkeys(impls, 2.0**20)

    monkeypatch.setattr(benchmark, "OUT", out)
    monkeypatch.setattr(benchmark.shutil, "which", lambda tool: tool)
    monkeypatch.setattr(benchmark, "sync", lambda impl: None)
    monkeypatch.setattr(benchmark, "hyperfine", hyperfine)
    monkeypatch.setattr(datasets, "ensure", lambda name, rows: data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--runs=1", "--models=kumo-tabular-small,tabicl-v2"],
    )
    with pytest.raises(SystemExit, match="hyperfine failed"):
        benchmark.main()

    rows = json.loads((out / "summary.json").read_text())
    assert [(r["model"], r["impl"]) for r in rows] == [
        ("kumo-tabular-small", "sdm"),
        ("kumo-tabular-small", "crake"),
    ]
    assert "## kumo-tabular-small" in (out / "summary.md").read_text()


@pytest.mark.parametrize("features", [1, 2, 3])
def test_too_few_synthetic_features_are_refused(features, monkeypatch, tmp_path):
    monkeypatch.setattr(datasets, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="at least 4 features"):
        datasets.ensure(f"synth{features}", 100)
    assert not list(tmp_path.iterdir())


def test_the_smallest_synthetic_table_has_both_classes(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets, "DATA", tmp_path)
    with np.load(datasets.ensure("synth4", 100)) as table:
        assert table["x"].shape == (400, 4)
        assert set(table["y"]) == set(table["y_test"]) == {"no", "yes"}


def test_the_mean_of_the_wins_is_the_roc_auc():
    rng = np.random.default_rng(0)
    positive = rng.random(200) < 0.3
    scores = (rng.normal(size=200) + positive).round(1)  # rounded, so that some tie
    wins = benchmark.wins(scores, positive)
    expected = roc_auc_score(positive, scores)
    assert wins[positive].mean() == pytest.approx(expected)
    assert wins[~positive].mean() == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["roc_auc", "log_loss"])
def test_the_margin_of_a_gap_matches_a_bootstrap(metric):
    rng = np.random.default_rng(0)
    truth = np.where(rng.random(1000) < 0.3, "b", "a")
    logits = (truth == "b") + rng.normal(size=(2, 1, 1000))
    positive = 1 / (1 + np.exp(-logits))
    ours, reference = np.stack([1 - positive, positive], axis=-1)

    def gap(rows):
        found = [
            benchmark.row_scores(["a", "b"], p[:, rows], truth[rows])[metric]
            for p in (ours, reference)
        ]
        return benchmark.mean_and_margin(
            metric, found[0] - found[1], truth[rows] == "b"
        )

    drawn = [gap(rng.integers(1000, size=1000))[0] for _ in range(1000)]
    _, margin = gap(np.arange(1000))
    assert margin == pytest.approx(1.96 * np.std(drawn), rel=0.1)


SHALLOW = {"setting": "shallow"}


class FakeTrees(BoostedTrees):
    """Its third setting is the best, after two rounds."""

    shallow = SHALLOW
    trained = ()

    def _sample(self, rng):
        self.drawn = getattr(self, "drawn", 0) + 1
        return {"setting": self.drawn}

    def _losses(self, x, codes, params):
        return [0.5, 0.1, 0.2] if params.get("setting") == 2 else [0.5, 0.4]

    def _train(self, x, codes, params, rounds):
        self.trained = params, rounds

    def _probability(self, booster, x):
        return np.full(len(x), 0.25)


@pytest.fixture(autouse=True)
def two_threads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")


def test_a_search_runs_as_many_fits_at_once_as_it_has_threads():
    together = threading.Barrier(2, timeout=10)

    class Meeting(FakeTrees):
        def _losses(self, x, codes, params):
            together.wait()
            return super()._losses(x, codes, params)

    trees = Meeting("fake-tuned")
    trees.fit("a", np.eye(2), np.array(["no", "yes"]))
    assert trees.trained == ({"setting": 2}, 2)


def test_only_the_tuned_variant_searches():
    for model, params in (("fake", {}), ("fake-shallow", FakeTrees.shallow)):
        trees = FakeTrees(model)
        trees.fit("a", np.eye(2), np.array(["no", "yes"]))
        assert trees.trained == (params, DEFAULT_ROUNDS)


def test_tuning_keeps_the_setting_and_rounds_with_the_lowest_loss():
    trees = FakeTrees("fake-tuned")
    trees.fit("a", np.eye(2), np.array(["no", "yes"]))
    assert trees.drawn == CANDIDATES - 1
    assert trees.trained == ({"setting": 2}, 2)
    classes, probabilities = trees.predict("a", np.eye(2))
    assert classes == ["no", "yes"]
    assert probabilities.tolist() == [[0.75, 0.25]] * 2


def parse(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["benchmark.py", *arguments])
    return benchmark.parse_args()


def test_the_default_models_are_those_the_implementations_run(monkeypatch):
    everything = benchmark.choose(parse(monkeypatch), 1000)
    assert everything == {
        m: list(benchmark.MODELS[m].impls) for m in benchmark.DEFAULT_MODELS
    }
    assert benchmark.choose(parse(monkeypatch, "--impls=lightgbm"), 1000) == {
        "lightgbm": ["lightgbm"],
        "lightgbm-shallow": ["lightgbm"],
        "lightgbm-tuned": ["lightgbm"],
    }


def test_a_large_case_leaves_out_what_is_too_large_unless_it_is_named(monkeypatch):
    chosen = benchmark.choose(parse(monkeypatch, "--large"), 10_000)
    assert chosen == {t: [t.partition("-")[0]] for t in benchmark.TREES} | {
        "kumo-tabular-small": ["sdm", "crake"],
        "tabdpt-1.3": ["crake"],
    }
    named = parse(monkeypatch, "--large", "--models=tabicl-v2,tabdpt-1.3")
    assert benchmark.choose(named, 10_000) == {
        m: list(benchmark.MODELS[m].impls) for m in ("tabicl-v2", "tabdpt-1.3")
    }
    with pytest.raises(SystemExit, match="choose --models"):
        benchmark.choose(parse(monkeypatch, "--large", "--impls=tabicl"), 10_000)


def test_the_large_case_is_added_only_when_asked_for(monkeypatch):
    assert benchmark.LARGE_CASE not in parse(monkeypatch).cases
    assert parse(monkeypatch, "--large").cases == [
        benchmark.DEFAULT_CASE,
        benchmark.LARGE_CASE,
    ]


def test_the_overview_and_the_chart_hold_every_model(tmp_path):
    truth = np.array(["a", "b", "a", "b"])
    rows, scores = [], {}
    for model, sure in (
        ("xgboost-tuned", 0.6),
        ("xgboost-shallow", 0.7),
        ("tabdpt-1.3", 0.8),
    ):
        impl = benchmark.MODELS[model].impls[0]
        p = np.where(truth == "b", [sure, sure, 0.7, 0.9], 1 - sure)
        found = np.stack([1 - p, p], axis=1)[None]
        scores["t:4", model, impl] = benchmark.row_scores(["a", "b"], found, truth)
        row = dict.fromkeys([*benchmark.OVERVIEW, "threads"], 1.0)
        rows.append(row | {"case": "t:4", "model": model, "impl": impl, "samples": {}})
    benchmark.add_gaps(rows, scores, {"t:4": truth == "b"})

    assert rows[0]["log_loss_gap"] == rows[0]["log_loss_gap_margin"] == 0
    assert rows[1]["log_loss_gap"] < 0
    lines = benchmark.overview(rows)
    assert [line.split(" | ")[0] for line in lines[2:]] == [
        "| xgboost-tuned",
        "| xgboost-shallow",
        "| tabdpt-1.3",
    ]
    plot.draw(rows, "t:4", tmp_path / "chart.svg")
    assert (tmp_path / "chart.svg").stat().st_size
