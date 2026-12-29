"""TabDPT's layers in Rust: `native/src/tabdpt.rs`, whose structs these mirror."""

import ctypes
from collections.abc import Iterator, Sequence

import torch
from torch import Tensor

from crake.models.tabdpt_network import Layer
from crake.native import by_input, library, pointer, pointers, units, unsupported

_ROWS_PER_JOB = 32
"""A fit's jobs have more only where a thread's part of a unit has room for them."""
_PAIRS_PER_THREAD = 1 << 21
"""Pairs of a row and a row it reads, per thread and unit of a fit: 10 to 20 ms."""
_ROWS_PER_THREAD = 512
"""The most per unit: with few rows to read, the rest of a job takes most of its time."""


class _Layer(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "attn_gain",
            "attn_bias",
            "q_proj",
            "q_gate",
            "q_gain",
            "k_proj",
            "k_gain",
            "v_proj",
            "out_proj",
            "ff_gain",
            "ff_bias",
            "up",
            "down",
        )
    ]


class _Net(ctypes.Structure):
    _fields_ = [
        ("layers", ctypes.POINTER(_Layer)),
        ("depth", ctypes.c_size_t),
        ("width", ctypes.c_size_t),
        ("heads", ctypes.c_size_t),
        ("ff", ctypes.c_size_t),
        ("label", ctypes.c_size_t),
    ]


class Cache(ctypes.Structure):
    _fields_ = [
        ("keys", ctypes.POINTER(ctypes.c_void_p)),
        ("values", ctypes.POINTER(ctypes.c_void_p)),
        ("passes", ctypes.c_size_t),
        ("rows", ctypes.c_size_t),
        ("scale", ctypes.c_float),
    ]


class TabDPTLoops:
    """Per layer, a context's keys are [passes, heads, channels, rows] here, the transpose
    of PyTorch's, and its values [passes, heads, rows, channels]."""

    def __init__(self, loops: ctypes.CDLL, layers: Sequence[Layer]) -> None:
        self._predict = loops.tabdpt_predict_rows
        self._fit = loops.tabdpt_fit_rows
        self._predict.restype = self._fit.restype = None
        self._block = loops.tabdpt_fit_block
        self._block.restype = ctypes.c_size_t
        first = layers[0]
        self._width, self._heads = first.width, first.heads
        ff = first.ff.down.in_features
        self._label = first.v_proj.in_features - self._width
        d, head = self._width, self._width // self._heads
        # Kept, since Rust holds only their addresses.
        self._weights = [
            [
                (layer.attn_norm.weight, (d,)),
                (layer.attn_norm.bias, (d,)),
                (by_input(layer.q_proj.weight), (d, d)),
                (by_input(layer.q_gate.weight), (d, self._heads)),
                (layer.q_norm.weight, (head,)),
                (by_input(layer.k_proj.weight), (d, d)),
                (layer.k_norm.weight, (head,)),
                (by_input(layer.v_proj.weight), (d + self._label, d)),
                (by_input(layer.out_proj.weight), (d, d)),
                (layer.ff_norm.weight, (d,)),
                (layer.ff_norm.bias, (d,)),
                (by_input(layer.ff.up.weight), (d, 2 * ff)),
                (by_input(layer.ff.down.weight), (ff, d)),
            ]
            for layer in layers
        ]
        addresses = (
            _Layer(*(pointer(w, *shape) for w, shape in weights))
            for weights in self._weights
        )
        self._net = _Net(
            layers=(_Layer * len(layers))(*addresses),
            depth=len(layers),
            width=d,
            heads=self._heads,
            ff=ff,
            label=self._label,
        )

    def cache(
        self, keys: Sequence[Tensor], values: Sequence[Tensor], scale: float
    ) -> Cache:
        """What a context keeps of every layer. It holds the tensors' addresses, so they
        must outlive it."""
        if not len(keys) == len(values) == self._net.depth:
            raise ValueError(f"{len(keys)} layers of keys, {len(values)} of values")
        passes, heads, rows, channels = values[0].shape
        if heads * channels != self._width or heads != self._heads:
            raise ValueError(f"{heads} heads of {channels} channels")
        return Cache(
            keys=pointers(keys, passes, heads, channels, rows),
            values=pointers(values, passes, heads, rows, channels),
            passes=passes,
            rows=rows,
            scale=scale,
        )

    def predict(self, x: Tensor, cache: Cache) -> None:
        """Take embedded query rows [passes, rows, width] through every layer, in place."""
        rows = x.shape[1]
        self._predict(
            ctypes.byref(self._net),
            ctypes.byref(cache),
            ctypes.c_size_t(rows),
            ctypes.c_void_p(pointer(x, cache.passes, rows, self._width)),
            ctypes.c_size_t(torch.get_num_threads()),
        )

    def fit_block(self, cache: Cache) -> int:
        """Context rows per job of `fit`, so that all threads are done at about the same
        time."""
        # A long context's jobs stay short, since a predict may wait for one.
        most = max(_ROWS_PER_JOB, _PAIRS_PER_THREAD // cache.rows)
        numbers = (torch.get_num_threads(), cache.passes, cache.rows, most)
        return int(self._block(*map(ctypes.c_size_t, numbers)))

    def fit_units(self, cache: Cache, block: int) -> Iterator[range]:
        """Splits a layer's jobs into parts for `fit`. Those of all passes are shared
        together, since a pass alone can have fewer jobs than there are threads."""
        most = min(_ROWS_PER_THREAD, _PAIRS_PER_THREAD // cache.rows)
        return units(_jobs(cache, block), most // block)

    def fit(
        self,
        layer: int,
        block: int,
        jobs: range,
        x: Tensor,
        labels: Tensor,
        cache: Cache,
    ) -> None:
        """Bring some rows to `layer`, and store their keys and values.

        `x` [passes, context rows, width] is every row's state, updated in place. All rows
        must have reached the layer before, whose keys and values these read. `labels`
        [passes, context rows, label width] are the encoded labels for this layer.
        """
        if block < 1:
            raise ValueError(f"jobs of {block} rows")
        count = _jobs(cache, block)
        if not (0 <= jobs.start <= jobs.stop <= count and jobs.step == 1):
            raise ValueError(f"{jobs} of {count} jobs")
        if not 0 <= layer < self._net.depth:
            raise ValueError(f"layer {layer} of {self._net.depth}")
        self._fit(
            ctypes.byref(self._net),
            ctypes.byref(cache),
            ctypes.c_size_t(layer),
            ctypes.c_size_t(block),
            ctypes.c_size_t(jobs.start),
            ctypes.c_size_t(len(jobs)),
            ctypes.c_void_p(pointer(x, cache.passes, cache.rows, self._width)),
            ctypes.c_void_p(pointer(labels, cache.passes, cache.rows, self._label)),
            ctypes.c_size_t(torch.get_num_threads()),
        )


def _jobs(cache: Cache, block: int) -> int:
    return cache.passes * -(-cache.rows // block)


def load(layers: Sequence[Layer]) -> TabDPTLoops | None:
    if (loops := library()) is None:
        return None
    first = layers[0]
    if first.width % (16 * first.heads) or first.ff.down.in_features % 4:
        return unsupported("TabDPT", "its heads aren't multiples of 16 channels wide")
    return TabDPTLoops(loops, layers)
