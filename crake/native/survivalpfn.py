"""SurvivalPFN's layers in Rust, and CausalPFN's, which are the same:
`native/src/survivalpfn.rs`, whose structs these mirror."""

import ctypes
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from crake.backend import Checkpoint
from crake.native import by_input, fit_units, library, pointer, pointers, unsupported

if TYPE_CHECKING:
    # CausalPFN's has the same fields, and either library may be missing.
    from survivalpfn.models.transformer_layer import TransformerEncoderLayer

KeysValues = tuple[tuple[Tensor, Tensor], ...]


class _Layer(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "attn_gain",
            "q_proj",
            "q_gain",
            "kv_proj",
            "k_gain",
            "out_proj",
            "out_gain",
        )
    ]


class _Net(ctypes.Structure):
    _fields_ = [
        ("layers", ctypes.POINTER(_Layer)),
        ("depth", ctypes.c_size_t),
        ("width", ctypes.c_size_t),
        ("heads", ctypes.c_size_t),
        ("eps", ctypes.c_float),
    ]


class _Cache(ctypes.Structure):
    _fields_ = [
        ("keys", ctypes.POINTER(ctypes.c_void_p)),
        ("values", ctypes.POINTER(ctypes.c_void_p)),
        ("rows", ctypes.c_size_t),
    ]


class SurvivalPFNLoops:
    """Per layer, a context's keys are [heads, channels, rows] here, the transpose of
    PyTorch's, and its values [heads, rows, channels]."""

    def __init__(
        self, loops: ctypes.CDLL, layers: "Sequence[TransformerEncoderLayer]"
    ) -> None:
        self._predict = loops.survivalpfn_predict_rows
        self._fit = loops.survivalpfn_fit_rows
        self._predict.restype = self._fit.restype = None
        d, heads = layers[0].embed_dim, layers[0].num_heads
        self._width, self._heads, self._channels = d, heads, d // heads
        # Kept, since Rust holds only their addresses.
        self._weights = [
            [
                (layer.attn_norm.weight, (d,)),
                (by_input(layer.q_proj.weight), (d, 3 * d)),
                (layer.q_norm.weight, (self._channels,)),
                (by_input(layer.kv_proj.weight), (d, 2 * d)),
                (layer.k_norm.weight, (self._channels,)),
                (by_input(layer.out_proj.weight), (d, d)),
                (layer.ff_norm.weight, (d,)),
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
            heads=heads,
            eps=layers[0].attn_norm.eps,
        )

    def fit(self, x: Tensor, checkpoint: Checkpoint) -> KeysValues:
        """Each layer's keys and values, from the embedded context rows x [rows, width].
        Overwrites x."""
        rows = len(x)
        keys_values = tuple(
            (
                x.new_empty(self._heads, self._channels, rows),
                x.new_empty(self._heads, rows, self._channels),
            )
            for _ in range(self._net.depth)
        )
        cache = self._cache(keys_values)
        for layer in range(self._net.depth):
            for unit in fit_units(rows, rows):
                self._fit(
                    ctypes.byref(self._net),
                    ctypes.byref(cache),
                    ctypes.c_size_t(layer),
                    ctypes.c_size_t(unit.start),
                    ctypes.c_size_t(len(unit)),
                    ctypes.c_void_p(pointer(x, rows, self._width)),
                    ctypes.c_size_t(torch.get_num_threads()),
                )
                checkpoint()
        return keys_values

    def predict(self, x: Tensor, keys_values: KeysValues) -> None:
        """Take embedded query rows x [rows, width] through every layer, in place."""
        self._predict(
            ctypes.byref(self._net),
            ctypes.byref(self._cache(keys_values)),
            ctypes.c_size_t(len(x)),
            ctypes.c_void_p(pointer(x, len(x), self._width)),
            ctypes.c_size_t(torch.get_num_threads()),
        )

    def _cache(self, keys_values: KeysValues) -> _Cache:
        if len(keys_values) != self._net.depth:
            raise ValueError(f"{len(keys_values)} layers of keys and values")
        keys, values = zip(*keys_values, strict=True)
        rows = values[0].shape[1]
        return _Cache(
            keys=pointers(keys, self._heads, self._channels, rows),
            values=pointers(values, self._heads, rows, self._channels),
            rows=rows,
        )


def load(
    network: str, layers: "Sequence[TransformerEncoderLayer]"
) -> SurvivalPFNLoops | None:
    """The loops for either library's layers, or None for PyTorch."""
    if (loops := library()) is None:
        return None
    if layers[0].embed_dim % (16 * layers[0].num_heads):
        return unsupported(network, "its heads aren't multiples of 16 channels wide")
    return SurvivalPFNLoops(loops, layers)
