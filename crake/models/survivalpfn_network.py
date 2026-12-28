"""SurvivalPFN's network on PyTorch, and CausalPFN's, which differs only in the epsilon of
its norms: the layers and weights. `crake.models.survivalpfn` and `crake.models.causalpfn`
run them, and `crake.native.survivalpfn` has the layers compiled."""

# Adapted from SurvivalPFN (Apache-2.0) and CausalPFN (CausalPFN License) and rewritten; see
# THIRD_PARTY_NOTICES.md.

from typing import Any

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor
from torch.nn import GELU, LayerNorm, Linear, Module, ModuleList, Parameter, Sequential

from crake.weights import without_values


class RMSNorm(Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = Parameter(torch.empty(width))

    def forward(self, x: Tensor) -> Tensor:
        # Not `torch.nn.RMSNorm`, whose rounding differs.
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Layer(Module):
    def __init__(self, width: int, heads: int, eps: float) -> None:
        super().__init__()
        self.width, self.heads, self.channels = width, heads, width // heads
        self.kv_proj = Linear(width, 2 * width, bias=False)
        self.q_proj = Linear(width, 3 * width, bias=False)
        self.out_proj = Linear(width, width, bias=False)
        self.attn_norm = RMSNorm(width, eps)
        self.ff_norm = RMSNorm(width, eps)
        self.q_norm = RMSNorm(self.channels, eps)
        self.k_norm = RMSNorm(self.channels, eps)


class Network(Module):
    """`config` is the `model` section of the settings stored with the weights."""

    def __init__(self, config: dict[str, Any], eps: float) -> None:
        super().__init__()
        width = config["emsize"]
        hidden = width * config["nhid_factor"]
        self.features: int = config["max_num_features"]
        self.bins: int = config["nbins"]
        self.encoder = Linear(self.features, width)
        self.y_encoder = Linear(1, width)
        self.xnorm = LayerNorm(width, bias=False)
        self.ynorm = LayerNorm(width, bias=False)
        self.transformer_encoder = ModuleList(
            Layer(width, config["nhead"], eps) for _ in range(config["nlayers"])
        )
        # Its first outputs are for classification, which neither model does.
        self.head = Sequential(
            Linear(width, hidden, bias=False),
            GELU(),
            Linear(hidden, config["max_num_classes"] + self.bins, bias=False),
        )


def load(repo: str, file: str, revision: str, eps: float) -> Network:
    path = hf_hub_download(repo, file, revision=revision)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    weights = {
        name.removeprefix("model."): weight
        for name, weight in checkpoint["model_state_dict"].items()
        if name.startswith("model.")  # The others are the edges of the bins.
    }
    with without_values():
        network = Network(checkpoint["model_config"]["model"], eps)
    network.load_state_dict(weights, assign=True)
    return network.eval()


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    return torch.where(mask, x, 0).sum(0, keepdim=True) / mask.sum(0, keepdim=True)


def masked_std(x: Tensor, mask: Tensor) -> Tensor:
    squares = torch.where(mask, masked_mean(x, mask) - x, 0) ** 2
    return (squares.sum(0, keepdim=True) / (mask.sum(0, keepdim=True) - 1)) ** 0.5
