"""`crake.models.blocks` in Rust, the transformer block of sdm that Kumo-Tabular and TabICL
share: `native/src/sdm.rs`, whose struct this mirrors. `kumo.py` and `tabicl.py` have the
two networks.
"""

import ctypes
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import Module

from crake.models import blocks as pytorch
from crake.models.blocks import GatedLogScale, LogScale, QASSMax
from crake.native import packed, packs_weights, pointer

_GATE = 64
"""Hidden channels of the gate on the queries, as in Rust."""


class Block(ctypes.Structure):
    _fields_ = [
        *(
            (name, ctypes.c_void_p)
            for name in (
                "q_gain",
                "q_bias",
                "kv_gain",
                "kv_bias",
                "q_proj",
                "q_proj_bias",
                "kv_proj",
                "kv_proj_bias",
                "factor",
                "gate_up",
                "gate_up_bias",
                "gate_down",
                "gate_down_bias",
                "out_proj",
                "out_proj_bias",
                "ff_gain",
                "ff_bias",
                "up",
                "up_bias",
                "down",
                "down_bias",
            )
        ),
        ("width", ctypes.c_size_t),
        ("heads", ctypes.c_size_t),
        ("stored_heads", ctypes.c_size_t),
        ("rms", ctypes.c_bool),
        ("packed", ctypes.c_bool),
    ]


class BlockWeights:
    """A block's weights as Rust reads them, without the query scaling, whose constant
    part depends on how many rows the queries read: `scaled` adds that."""

    def __init__(self, block: Module | Tensor) -> None:
        assert isinstance(block, pytorch.Block)
        attention, norm, ff = block.attn, block.query_norm, block.mlp
        read_norm = block.key_value_norm or norm
        width, heads = attention.channels, attention.heads
        self.width, self.heads = width, heads
        if width % (16 * heads):
            raise ValueError("the kernels need heads of a multiple of 16 channels")
        self._scaling = attention.query_scaling
        weight, bias = attention.qkv_lin.weight, attention.qkv_lin.bias
        fields: dict[str, tuple[Tensor | None, tuple[int, ...]]] = {
            "q_gain": (_weight(norm), (width,)),
            "q_bias": (_bias(norm), (width,)),
            "kv_gain": (_weight(read_norm), (width,)),
            "kv_bias": (_bias(read_norm), (width,)),
            "q_proj": (packed(weight[:width]), (width, width)),
            "q_proj_bias": (bias[:width], (width,)),
            "kv_proj": (packed(weight[width:]), (width, 2 * width)),
            "kv_proj_bias": (bias[width:], (2 * width,)),
            **_linear("out_proj", attention.out_lin, width, width),
            "ff_gain": (_weight(ff[0]), (width,)),
            "ff_bias": (_bias(ff[0]), (width,)),
            **_linear("up", ff[1], width, 2 * width),
            **_linear("down", ff[3], 2 * width, width),
        }
        if isinstance(self._scaling, QASSMax | GatedLogScale):
            gate = self._scaling.gate
            fields |= _linear("gate_up", gate[0], width // heads, _GATE)
            fields |= _linear("gate_down", gate[2], _GATE, width // heads)
        # Kept, since Rust holds only their addresses.
        self._tensors = fields
        self._block = Block(
            **{
                name: None if tensor is None else pointer(tensor, *shape)
                for name, (tensor, shape) in fields.items()
            },
            width=width,
            heads=heads,
            stored_heads=heads,
            rms=isinstance(norm, torch.nn.RMSNorm),
            packed=packs_weights(),
        )

    def scaled(self, rows: int) -> tuple[Block, Tensor | None]:
        """The block for queries that read so many rows, and what to keep alive with it."""
        copy = Block.from_buffer_copy(self._block)
        scaling = self._scaling
        if scaling is None:
            return copy, None
        length = torch.tensor([float(max(rows, 1))]).log()
        if type(scaling) is QASSMax:
            factor = scaling.scale(length)
        elif isinstance(scaling, LogScale):
            channels = copy.width // copy.heads
            factor = (length * scaling.head_scale).repeat_interleave(channels)
        else:
            raise ValueError(f"no compiled {type(scaling).__name__}")
        factor = factor.detach().contiguous()
        copy.factor = pointer(factor, copy.width)
        return copy, factor


def _weight(norm: Module) -> Tensor:
    assert isinstance(norm.weight, Tensor)
    return norm.weight


def _bias(norm: Module) -> Tensor | None:
    return getattr(norm, "bias", None)


def _linear(
    name: str, layer: Module, inputs: int, outputs: int
) -> dict[str, tuple[Tensor | None, tuple[int, ...]]]:
    assert isinstance(layer, torch.nn.Linear)
    return {
        name: (packed(layer.weight), (inputs, outputs)),
        f"{name}_bias": (layer.bias, (outputs,)),
    }


def blocks(
    weights: Sequence[BlockWeights], rows: int
) -> tuple["ctypes.Array[Block]", list[Tensor | None]]:
    """Consecutive blocks whose queries read as many rows, and what to keep alive."""
    scaled = [w.scaled(rows) for w in weights]
    return (Block * len(scaled))(*(b for b, _ in scaled)), [t for _, t in scaled]
