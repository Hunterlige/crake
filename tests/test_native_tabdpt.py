import parity
import pytest

pytest.importorskip("huggingface_hub")

from crake.api import Task
from crake.models import tabdpt

pytestmark = pytest.mark.weights


@pytest.fixture(scope="module")
def paths():
    return parity.load_paths(lambda: tabdpt.load(tabdpt.MODEL_ID))


# The network adds 64 rows of its own, so 121 leaves one after the vector loops.
@pytest.mark.parametrize(
    "case",
    [
        {"context": 121},
        {"context": 400, "classes": 3, "estimators": 3},
        {"context": 150, "classes": 20, "estimators": 2},
        {"context": 257, "real": True},
        {"context": 1001},
    ],
    ids=str,
)
def test_classification_equals_pytorch(paths, case):
    parity.check(paths, parity.case(tabdpt.MODEL_ID, Task.CLASSIFICATION, **case))


@pytest.mark.parametrize(
    "case",
    [{"context": 257, "real": True, "estimators": 2}, {"context": 1001}],
    ids=str,
)
def test_regression_equals_pytorch(paths, case):
    case = parity.case(tabdpt.MODEL_ID, Task.REGRESSION, **case)
    # PyTorch alone differs by 2.6e-4 between one row at a time and all at once.
    parity.check(paths, case, within=5e-4)


def test_a_fit_can_be_interrupted(paths):
    parity.check_checkpoints(
        paths, parity.case(tabdpt.MODEL_ID, Task.CLASSIFICATION, 121, estimators=2)
    )
