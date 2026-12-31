"""What any model on a GPU needs around it: a check of the device, what to do when its
memory is full, and calls that make it ready."""

import re
import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import Any, Protocol, cast

import numpy as np
import pyarrow as pa
import torch

from crake.api import (
    ClassificationResult,
    ColumnType,
    ContextSpec,
    CrakeError,
    OverloadedError,
    RegressionResult,
    Task,
    TooLargeError,
)
from crake.backend import Backend, Checkpoint
from crake.gpu import graphs


def check(device: str) -> None:
    """Raises a CrakeError of one line unless PyTorch can use this GPU."""
    named = re.fullmatch(r"cuda(?::(0|[1-9][0-9]*))?", device)
    if named is None:
        raise CrakeError(f"{device!r} is not a device; use cpu, cuda or cuda:N")
    if not torch.backends.cuda.is_built():
        raise CrakeError(
            f"PyTorch {torch.__version__} here is a build without CUDA; install one "
            "with it, as Crake's deployment guide shows"
        )
    try:
        with warnings.catch_warnings():
            # PyTorch may also say in a warning what it raises.
            warnings.filterwarnings("ignore", "CUDA initialization")
            torch.cuda.init()
    except RuntimeError as e:
        if "too old" in str(e):
            raise CrakeError(
                f"the NVIDIA driver is too old for PyTorch {torch.__version__}; update "
                "it, or install a PyTorch for an older CUDA, as Crake's deployment "
                "guide shows"
            ) from None
        reason = str(e).splitlines()[0]
        raise CrakeError(f"PyTorch can't use a GPU here: {reason}") from None
    count = torch.cuda.device_count()
    # Not by torch.device, which keeps 8 bits of the number: cuda:256 would be cuda:0.
    if int(named[1] or 0) >= count:
        raise CrakeError(f"there is no {device}; PyTorch sees {count} GPU(s), from 0")


def default_max_bytes(device: str) -> int:
    """For contexts, half of what the weights and other programs leave free. The other half
    is for what fits and predicts need while they run, which can be several times what the
    context keeps."""
    return _free_bytes(torch.device(device)) // 2


def _free_bytes(device: torch.device) -> int:
    # PyTorch keeps freed memory for itself, and uses that first.
    kept = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return torch.cuda.mem_get_info(device)[0] + kept


# Full memory


def _free(device: torch.device) -> None:
    """What PyTorch and the recorded calls keep for later."""
    graphs.clear(device)
    torch.cuda.empty_cache()


class _OnDevice(Protocol):
    device: torch.device


_weights: dict[torch.device, int] = {}
"""What models held on each GPU once the last of them was loaded."""


def refuse_when_full[C: Callable[..., Any]](fit: C) -> C:
    """Makes a backend's `fit` raise the engine's errors when the GPU has no room for it.
    On a CPU it changes nothing."""

    @wraps(fit)
    def guarded(self: _OnDevice, spec: ContextSpec, checkpoint: Checkpoint) -> Any:
        try:
            return fit(self, spec, checkpoint)
        except torch.OutOfMemoryError:
            pass
        # Only here is the memory of the fit free, since the error's traceback held it.
        _free(self.device)
        device = self.device
        free = f"{_free_bytes(device) / 2**30:.1f} GiB free on the GPU"
        contexts = torch.cuda.memory_allocated(device) - _weights.get(device, 0)
        if contexts < torch.cuda.mem_get_info(device)[1] // 100:
            # Then it would fail again, whichever contexts are closed.
            raise TooLargeError(f"the fit needs more memory than the {free}")
        raise OverloadedError(
            f"open contexts leave too little memory for the fit, with {free}"
        )

    return cast(C, guarded)


def halve_when_full[C: Callable[..., Any]](predict: C) -> C:
    """Makes a backend's `predict` answer in smaller parts when the GPU has no room for all
    rows at once, such as beside a large fit. On a CPU it changes nothing."""

    @wraps(predict)
    def guarded(self: _OnDevice, fitted: Any, rows: pa.Table) -> Any:
        try:
            return predict(self, fitted, rows)
        except torch.OutOfMemoryError:
            pass
        _free(self.device)
        if rows.num_rows <= 1:
            raise OverloadedError("the GPU has too little free memory for a predict")
        half = rows.num_rows // 2
        parts = [guarded(self, fitted, part) for part in (rows[:half], rows[half:])]
        return _joined(parts)

    return cast(C, guarded)


def _joined[R: ClassificationResult | RegressionResult](parts: list[R]) -> R:
    first = parts[0]
    if isinstance(first, ClassificationResult):
        names = ["probabilities"]
    else:
        names = ["values"] if first.means is None else ["values", "means"]
    arrays = {n: np.concatenate([getattr(p, n) for p in parts]) for n in names}
    return replace(first, **arrays)


# Start-up


def prepare[B: Backend[Any]](load: Callable[[], B], device: str) -> B:
    """Loads a model onto a GPU, and has it answer once: the first calls also load the
    kernels they need, for which the first callers would wait."""
    check(device)
    try:
        backend = load()
        _weights[torch.device(device)] = torch.cuda.memory_allocated(device)
        for task in backend.info.tasks:
            _call(backend, task)
    except torch.OutOfMemoryError:
        pass
    else:
        return backend
    free = _free_bytes(torch.device(device)) / 2**30
    raise CrakeError(
        f"{device} has too little free memory for the model: {free:.1f} GiB"
    )


def _call(backend: Backend[Any], task: Task) -> None:
    rows = 1000
    x = np.random.default_rng(0).normal(size=(rows, 8))
    columns = {f"x{i}": column.copy() for i, column in enumerate(x.T)}
    spec = ContextSpec(
        model=backend.info.id,
        task=task,
        rows=pa.table(columns | {"y": (x[:, 0] > 0).astype(np.int64)}),
        target="y",
        features=dict.fromkeys(columns, ColumnType.NUMERICAL),
    )
    fitted = backend.fit(spec, lambda: None)
    for count in (1, rows):
        backend.predict(fitted, spec.rows.slice(0, count).select([*columns]))
