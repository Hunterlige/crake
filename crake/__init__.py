"""An inference engine for tabular foundation models."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from crake.client import CrakeClient
    from crake.estimators import CrakeClassifier, CrakeRegressor
    from crake.local import AsyncLocalClient, LocalClient

__all__ = [
    "AsyncLocalClient",
    "CrakeClassifier",
    "CrakeClient",
    "CrakeRegressor",
    "LocalClient",
]

# Imported on first use, so that a server does not load the client's packages.
_MODULES = {
    "AsyncLocalClient": "local",
    "LocalClient": "local",
    "CrakeClient": "client",
    "CrakeClassifier": "estimators",
    "CrakeRegressor": "estimators",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"crake.{_MODULES[name]}"), name)
