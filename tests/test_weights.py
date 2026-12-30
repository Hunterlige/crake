from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import hf_hub_download

torch = pytest.importorskip("torch")

from crake import models
from crake.api import CrakeError, Task
from crake.weights import store_by_column


def linears(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.Linear)]


def test_only_the_layout_changes():
    model = torch.nn.Sequential(
        torch.nn.Linear(5, 7),
        torch.nn.Sequential(torch.nn.Linear(7, 3, bias=False)),
        torch.nn.LayerNorm(3),
    )
    before = {name: value.clone() for name, value in model.state_dict().items()}
    store_by_column(model)
    after = model.state_dict()
    assert before.keys() == after.keys()
    for name, value in before.items():
        assert torch.equal(after[name], value)
    assert [m.weight.stride() for m in linears(model)] == [(1, 7), (1, 3)]


@pytest.mark.weights
@pytest.mark.parametrize("name", ["tabdpt-1.3", "survivalpfn-v0.1", "causalpfn-v0"])
def test_loaded_models_store_weights_by_column(name):
    backend: Any = models.load(name)
    network = backend._model if name == "tabdpt-1.3" else backend._net
    assert linears(network)
    assert all(m.weight.mT.is_contiguous() for m in linears(network))


@pytest.mark.weights
@pytest.mark.parametrize("name", [n for n in models.MODULES if n != "tabpfn-3.5"])
def test_a_download_is_all_that_loading_needs(name, monkeypatch):
    fetched, needed = models.download(name), []

    def recorded(*args: Any, **options: Any) -> str:
        needed.append(hf_hub_download(*args, **options))
        return needed[-1]

    for module in ("kumo", "tabicl", "tabdpt", "survivalpfn"):
        network = f"crake.models.{module}_network.hf_hub_download"
        monkeypatch.setattr(network, recorded)
    models.load(name)
    assert fetched
    assert sorted(fetched) == sorted(needed)
    assert all(Path(file).is_file() for file in fetched)


@pytest.mark.weights
@pytest.mark.parametrize("task", [Task.CLASSIFICATION, Task.REGRESSION])
def test_kumo_loads_the_network_of_one_task(task):
    backend: Any = models.load("kumo-tabular-small", task)
    assert backend.info.tasks == {task}
    assert backend._networks.keys() == {task}


@pytest.mark.parametrize(
    ("name", "task"),
    [
        ("kumo-tabular-small", Task.SURVIVAL),
        ("tabicl-v2", Task.CLASSIFICATION),  # It would load both networks.
    ],
)
def test_a_task_that_can_not_be_loaded_alone_is_refused(name, task):
    with pytest.raises(CrakeError, match=name):
        models.load(name, task)
