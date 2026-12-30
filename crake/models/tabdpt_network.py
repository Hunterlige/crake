"""TabDPT's network on PyTorch: its layers and weights. `crake.models.tabdpt` runs them,
and `crake.native.tabdpt` has the layers compiled."""

# Adapted from TabDPT (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

import json
import math
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import Tensor
from torch.nn import (
    GELU,
    Embedding,
    LayerNorm,
    Linear,
    Module,
    ModuleList,
    Parameter,
    Sequential,
)

from crake.weights import without_values

REPO = "Layer6/TabDPT"
REVISION = "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a"
WEIGHTS = "tabdpt1_3.safetensors"


class RMSNorm(Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = Parameter(torch.empty(width))

    def forward(self, x: Tensor) -> Tensor:
        # Not `torch.nn.RMSNorm`, whose rounding differs.
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * self.weight


class SwiGLU(Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.up = Linear(width, 2 * hidden, bias=False)
        self.down = Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class Layer(Module):
    n0: Tensor
    max_len_f: Tensor
    kappa: Tensor

    def __init__(self, width: int, heads: int, hidden: int, label_width: int) -> None:
        super().__init__()
        self.width, self.heads, self.channels = width, heads, width // heads
        self.q_proj = Linear(width, width, bias=False)
        self.q_gate = Linear(width, heads, bias=False)
        self.k_proj = Linear(width, width, bias=False)
        self.v_proj = Linear(width + label_width, width, bias=False)
        self.out_proj = Linear(width, width, bias=False)
        self.attn_norm = LayerNorm(width)
        self.ff_norm = LayerNorm(width)
        self.ff = SwiGLU(width, hidden)
        self.q_norm = RMSNorm(self.channels)
        self.k_norm = RMSNorm(self.channels)
        for name in ("n0", "max_len_f", "kappa"):
            self.register_buffer(name, torch.empty(()))

    def scale(self, rows: int) -> float:
        """What attention scores are multiplied by: more in a longer context, up to
        `max_len_f` rows."""
        length = torch.tensor(float(rows)).minimum(self.max_len_f)
        growth = 1.0 + self.kappa * (length / self.n0).log().clamp(min=0.0)
        return float(growth / math.sqrt(self.channels))


class TabDPTNetwork(Module):
    """`config` is the `model` section of the settings stored with the weights."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        width, labels = config["emsize"], config["y_encoder_dim"]
        depth, hidden = config["nlayers"], config["ff_dim"]
        self.classes: int = config["max_num_classes"]
        self.features: int = config["max_num_features"]
        self.max_context_rows: int = config["max_eval_context"]
        self.bins: int = config["regression_bin_count"]
        self.bin_range = config["regression_bin_min"], config["regression_bin_max"]
        self.encoder = Linear(self.features, width)
        self.thinking_embed = Parameter(torch.empty(config["n_thinking_rows"], width))
        self.transformer_encoder = ModuleList(
            Layer(width, config["nhead"], hidden, labels) for _ in range(depth)
        )
        self.cls_y_encoders = ModuleList(
            Embedding(self.classes, labels) for _ in range(depth)
        )
        self.reg_y_encoders = ModuleList(
            Sequential(
                Linear(1, labels),
                GELU(),
                Linear(labels, labels),
                LayerNorm(labels, elementwise_affine=False),
            )
            for _ in range(depth)
        )
        self.head = Sequential(
            Linear(width, hidden), GELU(), Linear(hidden, self.classes + self.bins)
        )


def download() -> str:
    return hf_hub_download(REPO, WEIGHTS, revision=REVISION)


def load() -> TabDPTNetwork:
    with safe_open(download(), framework="pt") as f:
        config = json.loads(f.metadata()["cfg"])["model"]
        weights = {name: f.get_tensor(name) for name in f.keys()}  # noqa: SIM118 (not a dict)
    with without_values():
        network = TabDPTNetwork(config)
    network.load_state_dict(weights, assign=True)
    return network.eval()
