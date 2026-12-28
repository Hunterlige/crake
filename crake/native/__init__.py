"""The networks' compiled loops, which replace PyTorch's operations where they can run.

`native/` has their source. A backend asks this package's module for its network, and runs
PyTorch when it gets None: there is no library, or none of its kernels fit the network.
"""

import ctypes
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

LIBRARY = Path(__file__).with_name(
    "libcrake_native" + (".dylib" if sys.platform == "darwin" else ".so")
)
MODE = "CRAKE_NATIVE"
"""The environment variable that a model reads when it loads: 0 runs PyTorch, 1 fails where
the compiled loops can't run, and without it they run where they can."""

_BLOCK_ROWS = 32
"""Rows per job of a fit, as in the Rust sources."""
_PAIRS_PER_THREAD = 1 << 21
"""Pairs of a row and a row it reads, per thread and unit of a fit: 10 to 20 ms of TabDPT."""


def library() -> ctypes.CDLL | None:
    mode = os.environ.get(MODE, "")
    if mode == "0":
        return None
    loaded = _load()
    if loaded is None and mode == "1":
        raise RuntimeError(f"{MODE}=1, but the compiled loops can't run here")
    return loaded


@cache
def _load() -> ctypes.CDLL | None:
    try:
        loops = ctypes.CDLL(str(LIBRARY))
    except OSError as error:
        # Also when it is there but needs a newer macOS or glibc.
        reason = error if LIBRARY.exists() else "this install has none"
    else:
        if instructions(loops):
            return loops
        reason = "this CPU has no AVX2 and FMA"
    logger.warning("no compiled loops, so models run on PyTorch: %s", reason)
    return None


def instructions(loops: ctypes.CDLL) -> str | None:
    """Which vector instructions the loops use on this CPU, or None if they can't run."""
    loops.crake_instructions.restype = ctypes.c_char_p
    name: bytes | None = loops.crake_instructions()
    return name.decode() if name else None


def unsupported(network: str, reason: str) -> None:
    """Report a network that has to run on PyTorch although there is a library."""
    if os.environ.get(MODE) == "1":
        raise RuntimeError(f"{MODE}=1, but {network} can't run compiled: {reason}")
    logger.warning("%s runs on PyTorch: %s", network, reason)


def pointer(x: Tensor, *shape: int) -> int:
    """The address of `x`, which must have this shape: Rust reads whatever is there."""
    if x.shape != shape or x.dtype != torch.float32 or not x.is_contiguous():
        raise ValueError(
            f"expected contiguous float32 {shape}, not {x.dtype} {tuple(x.shape)}"
        )
    return x.data_ptr()


def pointers(tensors: Sequence[Tensor], *shape: int) -> "ctypes.Array[ctypes.c_void_p]":
    return (ctypes.c_void_p * len(tensors))(*(pointer(x, *shape) for x in tensors))


def by_input(weight: Tensor) -> Tensor:
    """A linear layer's weight as [inputs, outputs], which the loops read. No copy is made
    after `crake.weights.store_by_column`."""
    return weight.detach().mT.contiguous()


def units(count: int, per_thread: int) -> Iterator[range]:
    """Splits a step of a fit into parts, with so much of it for every thread. A checkpoint
    between two parts can change how many threads there are."""
    first = 0
    while first < count:
        size = torch.get_num_threads() * max(1, per_thread)
        yield range(first, min(count, first + size))
        first += size


def fit_units(rows: int, context_rows: int) -> Iterator[range]:
    """Splits a layer's `rows` into parts of some tens of milliseconds, each a whole number
    of jobs for every thread."""
    blocks = max(1, _PAIRS_PER_THREAD // (_BLOCK_ROWS * context_rows))
    return units(rows, blocks * _BLOCK_ROWS)
