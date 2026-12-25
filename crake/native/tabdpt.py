"""TabDPT's layers in Rust: `native/src/tabdpt.rs`, whose structs these mirror."""

import ctypes
import math
from collections.abc import Sequence

import torch
from tabdpt.model import TransformerEncoderLayer
from torch import Tensor

from crake.native import by_input, library, pointer, pointers, unsupported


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

    def __init__(
        self, loops: ctypes.CDLL, layers: Sequence[TransformerEncoderLayer]
    ) -> None:
        self._predict = loops.tabdpt_predict_rows
        self._fit = loops.tabdpt_fit_rows
        self._predict.restype = self._fit.restype = None
        first = layers[0]
        self._width, self._heads = first.embed_dim, first.num_heads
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
        must outlive it. A fit writes them one pass at a time, without the first axis."""
        if not len(keys) == len(values) == self._net.depth:
            raise ValueError(f"{len(keys)} layers of keys, {len(values)} of values")
        *passes, heads, rows, channels = values[0].shape
        if heads * channels != self._width or heads != self._heads:
            raise ValueError(f"{heads} heads of {channels} channels")
        return Cache(
            keys=pointers(keys, *passes, heads, channels, rows),
            values=pointers(values, *passes, heads, rows, channels),
            passes=math.prod(passes),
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

    def fit(
        self, layer: int, rows: range, x: Tensor, labels: Tensor, cache: Cache
    ) -> None:
        """Bring some rows of one pass to `layer`, and store their keys and values.

        `x` [context rows, width] is every row's state, updated in place. All rows must
        have reached the layer before, whose keys and values these read. `labels`
        [context rows, label width] are the encoded labels for this layer.
        """
        if not (0 <= rows.start <= rows.stop <= cache.rows and rows.step == 1):
            raise ValueError(f"{rows} of {cache.rows} context rows")
        if cache.passes != 1 or not 0 <= layer < self._net.depth:
            raise ValueError(f"layer {layer} of {cache.passes} passes")
        self._fit(
            ctypes.byref(self._net),
            ctypes.byref(cache),
            ctypes.c_size_t(layer),
            ctypes.c_size_t(rows.start),
            ctypes.c_size_t(len(rows)),
            ctypes.c_void_p(pointer(x, cache.rows, self._width)),
            ctypes.c_void_p(pointer(labels, cache.rows, self._label)),
            ctypes.c_size_t(torch.get_num_threads()),
        )


def load(layers: Sequence[TransformerEncoderLayer]) -> TabDPTLoops | None:
    if (loops := library()) is None:
        return None
    first = layers[0]
    if first.embed_dim % (16 * first.num_heads) or first.ff.down.in_features % 4:
        return unsupported("TabDPT", "its heads aren't multiples of 16 channels wide")
    return TabDPTLoops(loops, layers)
