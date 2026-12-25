"""An inference engine for tabular foundation models."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from crake.client import CrakeClient
    from crake.estimators import CrakeClassifier, CrakeRegressor

__all__ = ["CrakeClassifier", "CrakeClient", "CrakeRegressor"]

# Imported on first use, because a server does not need the client's dependencies.
_MODULES = {
    "CrakeClient": "client",
    "CrakeClassifier": "estimators",
    "CrakeRegressor": "estimators",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"crake.{_MODULES[name]}"), name)
