"""TabDPT's network against its authors' package, without its weights."""

import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tabdpt")

import parity
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabdpt.model import TabDPTModel
from tabdpt.utils import normalize_data, pad_x

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    RegressionResult,
    Task,
)
from crake.models.tabdpt import TabDPTBackend, _known_means, _standardization
from crake.models.tabdpt_network import TabDPTNetwork

CLASSES, BINS, FEATURES = 5, 30, 12
CONTEXT, ROWS = 90, 120


def networks() -> tuple[TabDPTModel, TabDPTNetwork]:
    theirs = TabDPTModel(
        dropout=0.0,
        enc_cell_dim=-1,
        n_out=CLASSES,
        regression_bin_count=BINS,
        regression_bin_min=-10,
        regression_bin_max=10,
        nhead=2,
        nhid=32,
        ninp=64,
        nlayers=3,
        num_features=FEATURES,
        base_len=16,
        max_len=1024,
        y_encoder_dim=8,
        n_thinking_rows=4,
        use_flash=False,
    ).eval()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in theirs.parameters():
            parameter.normal_(std=0.2, generator=generator)
    ours = TabDPTNetwork(
        {
            "emsize": 64,
            "max_num_classes": CLASSES,
            "regression_bin_count": BINS,
            "regression_bin_min": -10,
            "regression_bin_max": 10,
            "max_num_features": FEATURES,
            "max_eval_context": 1024,
            "nhead": 2,
            "ff_dim": 32,
            "nlayers": 3,
            "y_encoder_dim": 8,
            "n_thinking_rows": 4,
        }
    )
    ours.load_state_dict(theirs.state_dict())
    return theirs, ours.eval()


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled", "pytorch"])
@pytest.mark.parametrize("task", [Task.CLASSIFICATION, Task.REGRESSION])
def test_the_network_equals_upstream(task: Task, compiled: bool):
    theirs, ours = networks()
    backend = parity.load_path(lambda: TabDPTBackend(ours), compiled=compiled)
    x, y = parity.random_table(ROWS)
    x[0, 0] = 1e3  # Far enough out to be clipped.
    if task is Task.CLASSIFICATION:
        y = np.argsort(np.argsort(y)) * CLASSES // ROWS
    names = [f"f{i}" for i in range(x.shape[1])]
    rows = pa.table(dict(zip(names, x.T, strict=True)))
    spec = ContextSpec(
        model="tabdpt-1.3",
        task=task,
        rows=rows[:CONTEXT].append_column("y", pa.array(y[:CONTEXT])),
        target="y",
        features=dict.fromkeys(names, ColumnType.NUMERICAL),
        num_estimators=1,
    )
    fitted = backend.fit(spec, lambda: None)
    result = backend.predict(fitted, rows[CONTEXT:])

    scaled = StandardScaler().fit(x[:CONTEXT]).transform(x)
    inputs = torch.tensor(scaled).float()[:, fitted.orders[0]]
    target = torch.tensor(y[:CONTEXT]).float()
    normalized, mean, std = normalize_data(target, return_mean_std=True)
    if task is Task.REGRESSION:
        target = normalized
    with torch.no_grad():
        outputs = theirs(
            pad_x(inputs, FEATURES)[None], target[None], task is Task.CLASSIFICATION
        )[:, 0]
    if task is Task.CLASSIFICATION:
        assert isinstance(result, ClassificationResult)
        actual, expected = result.probabilities, outputs[:, :CLASSES].softmax(-1)
    else:
        assert isinstance(result, RegressionResult) and result.means is not None
        borders = torch.linspace(-10, 10, BINS + 1) * std + mean
        centers = (borders[:-1] + borders[1:]) / 2
        actual = result.means
        expected = (outputs[:, CLASSES:].softmax(-1) * centers).sum(-1)
    assert np.ptp(actual, axis=0).max() > 0.01
    np.testing.assert_allclose(actual, expected.numpy(), rtol=0, atol=2e-5)


@pytest.mark.filterwarnings("ignore:overflow", "ignore:invalid value")
@pytest.mark.parametrize("rows", [2, 9, 200, 3000])
def test_columns_are_standardized_as_scikit_learn_does(rows: int):
    draws = np.random.default_rng(rows)
    x = draws.normal(size=(rows, 60)) * 10.0 ** draws.integers(-160, 150, 60)
    x[:, :20] = draws.normal(size=(rows, 20)) + 10.0 ** draws.integers(0, 17, 20)
    x[:, 20:25] = 0.1  # Its mean is rounded, so its variance is not 0.
    x[:, 25] = 0.0
    x[:, 26] = 1e308  # The sum overflows.
    x[draws.random(x.shape) < 0.2] = np.nan
    x[:, 27] = np.nan

    means = _known_means(x)
    np.testing.assert_array_equal(means, SimpleImputer().fit(x).statistics_)
    kept = np.flatnonzero(~np.isnan(means))
    assert 27 not in kept and len(kept) >= 40
    filled = np.where(np.isnan(x), means, x).take(kept, axis=1)
    expected = StandardScaler().fit(filled)
    mean, scale = _standardization(filled)
    np.testing.assert_array_equal(mean, expected.mean_)
    np.testing.assert_array_equal(scale, expected.scale_)
    np.testing.assert_array_equal((filled - mean) / scale, expected.transform(filled))


def test_the_model_does_not_import_scikit_learn():
    code = "import sys, crake.models.tabdpt; sys.exit('sklearn' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
