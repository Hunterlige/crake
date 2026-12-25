import copy
from dataclasses import replace
from typing import Any

import numpy as np
import parity
import pyarrow as pa
import pytest
import torch

pytest.importorskip("causalpfn")
pytest.importorskip("survivalpfn")

from crake.api import ColumnType, ContextSpec, Task
from crake.models import causalpfn, survivalpfn

pytestmark = pytest.mark.weights


@pytest.fixture(scope="module", params=[survivalpfn, causalpfn])
def model(request):
    return request.param


@pytest.fixture(scope="module")
def paths(model):
    return parity.load_paths(lambda: model.load(model.MODEL_ID))


def make_case(model, context):
    return labeled(model, parity.case(model.MODEL_ID, Task.REGRESSION, context))


def labeled(model, case):
    context = case.spec.rows.num_rows
    flags = np.random.default_rng(1).integers(0, 2, context)
    flags[:2] = 0, 1  # The effect of a treatment needs both.
    y = case.spec.rows["y"].to_numpy()
    if model is causalpfn:
        changes = {"task": Task.TREATMENT_EFFECT, "treatment": "flag"}
    else:
        changes = {"task": Task.SURVIVAL, "event": "flag"}
        y = np.exp(y)
    rows = case.spec.rows.drop_columns("y")
    rows = rows.append_column("y", pa.array(y)).append_column("flag", pa.array(flags))
    return replace(case, spec=replace(case.spec, rows=rows, **changes))


@pytest.mark.parametrize("context", [5, 121, 1001, 2500])
def test_answers_equal_pytorchs(paths, model, context):
    # Effects are in spreads of the target. On these tables PyTorch is up to 1.0e-5 from
    # the network in float64.
    within = 2e-5 if model is causalpfn else 1e-5
    parity.check(paths, make_case(model, context), within=within)


def test_a_fit_can_be_interrupted(paths, model):
    parity.check_checkpoints(paths, make_case(model, 121))


# Stands in for the compiled loops, with PyTorch in float64.
class Exact:
    def __init__(self, layers):
        self._layers: list[Any] = [copy.deepcopy(layer).double() for layer in layers]
        for layer in self._layers:
            for name in ("attn_norm", "q_norm", "k_norm", "ff_norm"):
                # The libraries' own norms compute in float32 whatever they are given.
                ours = getattr(layer, name)
                norm = torch.nn.RMSNorm(ours.weight.shape, eps=ours.eps)
                norm.weight = ours.weight
                setattr(layer, name, norm)

    def fit(self, x, checkpoint):
        x = x.double()[None]
        keys_values = []
        for layer in self._layers:
            keys_values.append(survivalpfn._keys_values(layer, x))
            x = survivalpfn._attend(layer, x, *keys_values[-1])
        return tuple(keys_values)

    def predict(self, x, keys_values):
        h = x.double()[None]
        for layer, (k, v) in zip(self._layers, keys_values, strict=True):
            h = survivalpfn._attend(layer, h, k, v)
        x.copy_(h[0])


def random_case(model, kind, seed):
    context = 8 if kind == "8 rows" else 200
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(context + 64, 6))
    y = 0.5 * x[:context, 0] + 0.3 * rng.normal(size=context)
    if kind == "zeros and ones":
        x, y = (x > 0).astype(float), (y > 0).astype(float)
    elif kind == "half missing":
        x[rng.random(x.shape) < 0.5] = np.nan
    names = [f"f{i}" for i in range(6)]
    columns = [pa.array(column, from_pandas=True) for column in x.T]
    rows = pa.table(dict(zip(names, columns, strict=True)))
    spec = ContextSpec(
        model=model.MODEL_ID,
        task=Task.REGRESSION,
        rows=rows[:context].append_column("y", pa.array(y)),
        target="y",
        features=dict.fromkeys(names, ColumnType.NUMERICAL),
    )
    return labeled(model, parity.Case(spec, rows[context:]))


@pytest.mark.parametrize("kind", ["8 rows", "zeros and ones", "half missing"])
def test_rounding_is_like_pytorchs(paths, model, kind):
    # In 400 contexts of 4 to 10 rows, SurvivalPFN's paths differed by up to 5e-3, and each
    # by as much from float64. So this compares their errors, not their answers.
    exact = parity.load_path(lambda: model.load(model.MODEL_ID), compiled=False)
    exact._loops = Exact(exact._layers)
    errors = []
    for seed in range(20):
        spec, queries = (case := random_case(model, kind, seed)).spec, case.queries
        truth, *ours = (
            backend.predict(backend.fit(spec, lambda: None), queries)
            for backend in (exact, paths.compiled, paths.pytorch)
        )
        errors.append([parity.difference(o, truth, spec) for o in ours])
    compiled, pytorch = np.median(errors, axis=0)
    assert compiled <= 2 * pytorch
