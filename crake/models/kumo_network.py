"""Kumo-Tabular's network on PyTorch. `crake.native.kumo` has it compiled."""

# Adapted from structured-data-models (Apache-2.0), whose cells' embedding is adapted from
# TabFM (Apache-2.0), and rewritten; see THIRD_PARTY_NOTICES.md.

from dataclasses import dataclass, field
from functools import partial

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor
from torch.nn import GELU, Identity, Linear, Module, ModuleList, Parameter, Sequential

from crake.api import QUANTILE_LEVELS, Task
from crake.backend import Checkpoint
from crake.models.blocks import (
    Block,
    GatedLogScale,
    InducedBlock,
    LogScale,
    Stored,
    embed_labels,
    label_layer,
    rename,
    turns,
)
from crake.weights import without_values

REPO = "nvidia/Kumo-Tabular"
REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"  # v1.0.1

CLASSES = 10
READOUTS = 4
_FREQUENCIES = 32
SHIFTS = (0, 1, 3)
"""Each cell is embedded with those so many columns on, around the end of the row."""


@dataclass(frozen=True)
class Size:
    width: int
    layers: int
    points: int
    row_width: int
    row_layers: int
    row_heads: int
    stored_heads: int
    """How many heads of the context's rows queries read."""
    heads: int = 4

    @property
    def row_nbytes(self) -> int:
        """What a context keeps of each row, per pass: a key and a value in every layer."""
        channels = self.stored_heads * self.row_width // self.row_heads
        return 2 * 4 * self.row_layers * channels


SIZES = {
    "small": Size(128, 4, 128, 512, 12, 8, 8),
    "medium": Size(256, 6, 256, 512, 24, 8, 2),
    "large": Size(256, 6, 256, 1024, 24, 16, 2),
}

_SMALL = 1 << 16
"""Numbers in the largest weight, the inducing points, that is not a linear layer's."""

_NAMES = (
    ("y_emb.", "labels."),
    ("y_lin.", "labels."),
    (".sdpa.query_scaling.", ".query_scaling."),
    # All blocks have the same frequencies.
    ("row_blocks.0.attn.query_transform.0.inv_freq", "inv_freq"),
)


@dataclass(frozen=True, eq=False)
class Cache:
    """What queries read, of one pass or, with one more dimension, of several."""

    categorical: Tensor
    """[columns]"""
    means: Tensor
    """[1, columns]: what replaces missing numbers."""
    columns: list[Stored] = field(default_factory=list)
    rows: list[Stored] = field(default_factory=list)


_block = partial(Block, norm=torch.nn.RMSNorm, context_norm=True, head_norm=True)


class CellEmbedding(Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        group = len(SHIFTS)
        self.num_freq = Parameter(torch.empty(group, _FREQUENCIES))
        self.cat_freq = Parameter(torch.empty(group, _FREQUENCIES))
        self.num_lin = Linear(2 * _FREQUENCIES, width)
        self.cat_lin = Linear(2 * _FREQUENCIES, width)
        self.nan_lin = Linear(group, width, bias=False)

    def forward(self, x: Tensor, cache: Cache, out: Tensor) -> None:
        """Embeds the cells x [..., rows, columns] into out [..., rows, columns, width]."""
        columns = x.shape[-1]
        shifts = torch.tensor(SHIFTS, device=x.device)
        group = (torch.arange(columns, device=x.device)[:, None] + shifts) % columns
        x = x[..., group]
        missing = x.isnan()
        x = torch.where(missing, cache.means[..., group], x)

        categorical = cache.categorical[..., group, None]
        frequencies = torch.where(categorical, self.cat_freq, self.num_freq)
        weight = torch.where(
            categorical[..., None], self.cat_lin.weight, self.num_lin.weight
        )
        bias = torch.where(categorical, self.cat_lin.bias, self.num_lin.bias).sum(-2)
        # By column, as the product below reads them.
        angles = x.transpose(-3, -2)[..., None] * frequencies[..., None, :, :]
        waves = angles.new_empty(*angles.shape[:-1], 2 * _FREQUENCIES)
        torch.sin(angles, out=waves[..., :_FREQUENCIES])
        torch.cos(angles, out=waves[..., _FREQUENCIES:])
        del angles
        weight = weight.transpose(-3, -2).flatten(-2).mT
        torch.matmul(waves.flatten(-2), weight, out=out.transpose(-3, -2))
        out += bias[..., None, :, :]
        out += self.nan_lin(missing.to(out.dtype))


class RowEmbedding(Module):
    def __init__(self, size: Size, classes: int) -> None:
        super().__init__()
        width, heads = size.width, size.heads
        self.channels = width
        self.cell_embedding = CellEmbedding(width)
        self.labels = label_layer(classes, width, bias=False)
        self.readout_token = Parameter(torch.empty(READOUTS, width))
        self.inv_freq = Parameter(torch.empty(width // heads // 2))
        self.col_blocks = ModuleList(
            InducedBlock(
                width,
                size.points,
                _block(width, heads, scaling=LogScale(heads)),
                _block(width, heads),
            )
            for _ in range(size.layers)
        )
        self.row_blocks = ModuleList(
            _block(width, heads, scaling=GatedLogScale(width // heads, heads))
            for _ in range(size.layers)
        )
        self.norm = torch.nn.RMSNorm(width)

    def forward(
        self, x: Tensor, labels: Tensor | None, cache: Cache, checkpoint: Checkpoint
    ) -> Tensor:
        *batch, rows, columns = x.shape
        tokens = x.new_empty(*batch, rows, READOUTS + columns, self.channels)
        readouts = tokens[..., :READOUTS, :]
        readouts[:] = self.readout_token
        self.cell_embedding(x, cache, tokens[..., READOUTS:, :])
        cells = tokens[..., READOUTS:, :].transpose(-3, -2)
        if labels is not None:
            cells += embed_labels(self.labels, labels)
        turn = turns(self.inv_freq, tokens.shape[-2])
        for i, (column, row) in enumerate(
            zip(self.col_blocks, self.row_blocks, strict=True)
        ):
            assert isinstance(column, InducedBlock) and isinstance(row, Block)
            if labels is not None:
                cache.columns.append(column.store(cells, checkpoint))
            column(cells, cache.columns[i], checkpoint)
            query = readouts if i == len(self.row_blocks) - 1 else tokens
            row(query, row.store(tokens, turn), checkpoint, turn=turn, out=query)
        return self.norm(readouts).flatten(-2)


class RowReading(Module):
    def __init__(self, size: Size, classes: int) -> None:
        super().__init__()
        width, heads = size.row_width, size.row_heads
        self.stored_heads = size.stored_heads
        self.labels = label_layer(classes, width, bias=False)
        self.layers = ModuleList(
            _block(width, heads, scaling=LogScale(heads))
            for _ in range(size.row_layers)
        )
        self.norm = torch.nn.RMSNorm(width)
        self.head = Sequential(
            Linear(width, 2 * width),
            GELU(),
            Linear(2 * width, classes or len(QUANTILE_LEVELS)),
        )

    def store(
        self, x: Tensor, labels: Tensor, cache: Cache, checkpoint: Checkpoint
    ) -> None:
        x += embed_labels(self.labels, labels)
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, Block)
            stored = layer.store(x)
            if i < len(self.layers) - 1:
                layer(x, stored, checkpoint, out=x)
            if self.stored_heads < stored.keys.shape[-2]:
                stored = Stored(
                    *(t[..., : self.stored_heads, :].clone() for t in stored)
                )
            cache.rows.append(stored)

    def forward(self, x: Tensor, cache: Cache, checkpoint: Checkpoint) -> Tensor:
        for layer, stored in zip(self.layers, cache.rows, strict=True):
            x = layer(x, stored, checkpoint, out=x)
        return self.head(self.norm(x))


class KumoNetwork(Module):
    """For classes, or for quantiles when there are none."""

    def __init__(self, size: Size, classes: int) -> None:
        super().__init__()
        joined = READOUTS * size.width
        self.row_embedding = RowEmbedding(size, classes)
        self.row_project = (
            Identity() if joined == size.row_width else Linear(joined, size.row_width)
        )
        self.icl_block = RowReading(size, classes)

    def fit(
        self, x: Tensor, labels: Tensor, categorical: Tensor, checkpoint: Checkpoint
    ) -> Cache:
        """Of a context's rows [rows, columns], with their labels [rows] and which columns
        are categorical."""
        cache = Cache(categorical, x.nanmean(-2, keepdim=True).nan_to_num_(0.0))
        x = self.row_project(self.row_embedding(x, labels, cache, checkpoint))
        self.icl_block.store(x, labels, cache, checkpoint)
        return cache

    def forward(self, x: Tensor, cache: Cache) -> Tensor:
        """The outputs [..., rows, outputs] of rows [..., rows, columns]."""
        x = self.row_project(self.row_embedding(x, None, cache, _nothing))
        return self.icl_block(x, cache, _nothing)


def _nothing() -> None:
    pass


def download(size: str, task: Task) -> str:
    kind = "classifier" if task is Task.CLASSIFICATION else "regressor"
    return hf_hub_download(REPO, f"{size}/{kind}.pt", revision=REVISION)


def load(size: str, task: Task, device: str = "cpu") -> KumoNetwork:
    classified = task is Task.CLASSIFICATION
    path = download(size, task)
    # Mapped, a weight that the loops copy into another layout is never in memory twice.
    # They keep the small ones as they are, whose copies let go of the file.
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    weights = {
        name: weight.clone() if weight.numel() <= _SMALL else weight
        for name, weight in rename(weights, _NAMES).items()
        if "_transform." not in name
    }
    with without_values():
        network = KumoNetwork(SIZES[size], CLASSES if classified else 0)
    network.load_state_dict(weights, assign=True)
    return network.to(device).eval()
