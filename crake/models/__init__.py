"""The models Crake can load, each behind `crake.backend.Backend`."""

import importlib
from typing import Any

from crake.api import ModelNotFoundError
from crake.backend import Backend

# Each module has `load(model_id) -> Backend`, and is imported only when one of its
# models is loaded, since its dependencies are optional.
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


def load(model_id: str) -> Backend[Any]:
    if model_id not in MODULES:
        raise ModelNotFoundError(f"unknown model {model_id!r}; use one of {[*MODULES]}")
    return importlib.import_module(f"crake.models.{MODULES[model_id]}").load(model_id)
