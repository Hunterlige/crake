"""The models Crake can load, each behind `crake.backend.Backend`."""

import importlib
from typing import Any

from crake.api import CrakeError, ModelNotFoundError, Task
from crake.backend import Backend

# Each module has `load(model_id) -> Backend` and `download(model_id) -> list[str]`, and is
# imported only when one of its models is needed, since TabPFN's package is optional.
MODULES = {
    "kumo-tabular-small": "kumo",
    "kumo-tabular-medium": "kumo",
    "kumo-tabular-large": "kumo",
    "tabicl-v2": "tabicl",
    "tabdpt-1.3": "tabdpt",
    "survivalpfn-v0.1": "survivalpfn",
    "causalpfn-v0": "causalpfn",
    "tabpfn-3.5": "tabpfn",
}
# Those with a network for each task, whose functions also take the task to load alone.
_NETWORK_PER_TASK = {"kumo"}


def load(model_id: str, task: Task | None = None) -> Backend[Any]:
    """With `task`, only its network is loaded, and the model refuses other tasks. That
    saves the memory of the others."""
    module = _module(model_id, task)
    return module.load(model_id) if task is None else module.load(model_id, task)


def download(model_id: str, task: Task | None = None) -> list[str]:
    """Fetch the weights that `load` needs, unless they are here already, and return their
    files. It needs no memory for the model."""
    module = _module(model_id, task)
    files = module.download
    return files(model_id) if task is None else files(model_id, task)


def _module(model_id: str, task: Task | None) -> Any:
    if model_id not in MODULES:
        raise ModelNotFoundError(f"unknown model {model_id!r}; use one of {[*MODULES]}")
    name = MODULES[model_id]
    if task is not None and name not in _NETWORK_PER_TASK:
        able = [i for i, module in MODULES.items() if module in _NETWORK_PER_TASK]
        raise CrakeError(
            f"{model_id} can't be loaded for one task, as only {able} can; "
            "load it without a task"
        )
    return importlib.import_module(f"crake.models.{name}")
