"""TabICLv2's network on PyTorch. `crake.native.tabicl` has it compiled."""

# Adapted from structured-data-models (Apache-2.0) and TabICL (BSD-3-Clause) and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor
from torch.nn import GELU, LayerNorm, Linear, Module, ModuleList, Parameter, Sequential

from crake.api import QUANTILE_LEVELS, Task
from crake.backend import Checkpoint
from crake.models.blocks import (
    Block,
    InducedBlock,
    QASSMax,
    Stored,
    embed_labels,
    label_layer,
    rename,
    turns,
)
from crake.weights import without_values

REPO = "jingang/TabICL"
REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"

CLASSES = 10
TEMPERATURE = 0.9
_WIDTH = 128
_HEADS = 8
_POINTS = 128
_READOUTS = 4
_LAYERS = 3
_ROW_LAYERS = 12
ROW_NBYTES = 2 * 4 * _ROW_LAYERS * _READOUTS * _WIDTH
"""What a context keeps of each row, per estimator: a key and a value in every layer."""
_SHIFTS = (1, 2, 4)
"""A token embeds the cells so many columns on, around the end of the row."""
_ROWS_AT_ONCE = 1 << 16
"""Rows whose tokens read each other at once, which bounds the memory of wide contexts."""

_NAMES = (
    ("y_encoder.", "labels."),
    ("col_embedder.in_linear.", "row_embedding.lin."),
    ("col_embedder.tf_col.blocks.", "row_embedding.col_layers."),
    ("col_embedder.", "row_embedding."),
    ("row_interactor.cls_tokens", "row_embedding.readout_token"),
    ("row_interactor.tf_row.blocks.", "row_embedding.row_layers."),
    ("row_interactor.tf_row.rope.freqs", "row_embedding.inv_freq"),
    ("row_interactor.out_ln.", "row_embedding.norm."),
    ("icl_predictor.tf_icl.blocks.", "icl_block.layers."),
    ("icl_predictor.ln.", "icl_block.norm."),
    ("icl_predictor.decoder.", "icl_block.head."),
    ("icl_predictor.", "icl_block."),
    (".ind_vectors", ".inducing_points"),
    (".multihead_attn1.", ".inducing_block."),
    (".multihead_attn2.", ".output_block."),
    (".attn.in_proj_", ".attn.qkv_lin."),
    (".attn.out_proj.", ".attn.out_lin."),
    (".attn.ssmax_layer.base_mlp.", ".attn.query_scaling.scale."),
    (".attn.ssmax_layer.query_mlp.", ".attn.query_scaling.gate."),
    (".norm1.", ".query_norm."),
    (".norm2.", ".mlp.0."),
    (".linear1.", ".mlp.1."),
    (".linear2.", ".mlp.3."),
)


@dataclass(frozen=True, eq=False)
class Node[Rows]:
    """A choice between groups of classes, or between the classes of a group."""

    classes: int
    rows: Rows | None
    """What queries read of the node's own rows. None for a group's only class."""
    children: list["Node[Rows]"] = field(default_factory=list)


@dataclass(frozen=True, eq=False)
class Cache:
    """What queries read, of one estimator or, with one more dimension, of several."""

    columns: list[Stored]
    tree: Node[list[Stored]]


class RowEmbedding(Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        norm = partial(LayerNorm, bias=classes > 0)
        block = partial(Block, _WIDTH, _HEADS, norm, context_norm=False)
        self.lin = Linear(len(_SHIFTS), _WIDTH)
        self.labels = label_layer(classes, _WIDTH, bias=True)
        self.col_layers = ModuleList(
            InducedBlock(
                _WIDTH,
                _POINTS,
                block(scaling=QASSMax(_WIDTH // _HEADS, _HEADS)),
                block(),
            )
            for _ in range(_LAYERS)
        )
        self.readout_token = Parameter(torch.empty(_READOUTS, _WIDTH))
        self.inv_freq = Parameter(torch.empty(_WIDTH // _HEADS // 2))
        self.row_layers = ModuleList(block() for _ in range(_LAYERS))
        self.norm = norm(_WIDTH)

    def forward(
        self,
        x: Tensor,
        labels: Tensor | None,
        classes: int,
        stored: list[Stored],
        checkpoint: Checkpoint,
    ) -> Tensor:
        """Rows [..., rows, readouts * width] from x [..., rows, columns]. With labels these
        are a context's, whose keys and values are added to `stored`."""
        columns = x.shape[-1]
        # Each digit of a class is embedded on its own, and their cells are averaged.
        count = len(_bases(classes))
        digits = (count,) if count > 1 else ()
        if labels is not None and digits:
            labels = by_digit(labels, classes)

        group = (torch.arange(columns)[:, None] + torch.tensor(_SHIFTS)) % columns
        cells = x[..., group].transpose(-3, -2)
        weight = self.lin.weight.t()
        batches = math.prod(cells.shape[:-2])
        embedded = torch.bmm(
            cells.reshape(batches, *cells.shape[-2:]), weight.expand(batches, -1, -1)
        )
        embedded = embedded.add_(self.lin.bias).view(*cells.shape[:-1], _WIDTH)
        # By token and then by row.
        *batch, _, rows, _ = embedded.shape
        tokens = torch.empty(*digits, *batch, _READOUTS + columns, rows, _WIDTH)
        cells = tokens[..., _READOUTS:, :, :]
        cells[:] = embedded
        del embedded
        if labels is not None:
            cells += embed_labels(self.labels, labels).unsqueeze(-3)
        for i, layer in enumerate(self.col_layers):
            assert isinstance(layer, InducedBlock)
            if labels is not None:
                stored.append(layer.store(cells, checkpoint))
            layer(cells, stored[i], checkpoint)
        if digits:
            tokens = tokens.mean(dim=0)

        by_row = tokens.transpose(-3, -2)
        by_row[..., :_READOUTS, :] = self.readout_token
        turn = turns(self.inv_freq, _READOUTS + columns)
        for part in by_row.split(_ROWS_AT_ONCE, dim=-3):
            for i, layer in enumerate(self.row_layers):
                assert isinstance(layer, Block)
                last = i == len(self.row_layers) - 1
                query = part[..., :_READOUTS, :] if last else part
                layer(query, layer.store(part, turn), checkpoint, turn=turn, out=query)
        return self.norm(by_row[..., :_READOUTS, :]).flatten(-2)


class RowReading(Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        width = _READOUTS * _WIDTH
        norm = partial(LayerNorm, bias=classes > 0)
        self.labels = label_layer(classes, width, bias=True)
        self.layers = ModuleList(
            Block(
                width,
                _HEADS,
                norm,
                context_norm=False,
                scaling=QASSMax(width // _HEADS, _HEADS),
            )
            for _ in range(_ROW_LAYERS)
        )
        self.norm = norm(width)
        self.head = Sequential(
            Linear(width, 2 * width),
            GELU(),
            Linear(2 * width, classes or len(QUANTILE_LEVELS)),
        )

    def fit(
        self, x: Tensor, labels: Tensor, classes: int, checkpoint: Checkpoint
    ) -> Node[list[Stored]]:
        return grow(x, labels, classes, partial(self._store, checkpoint))

    def _store(self, checkpoint: Checkpoint, x: Tensor, labels: Tensor) -> list[Stored]:
        x = x + embed_labels(self.labels, labels)
        rows = []
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, Block)
            rows.append(layer.store(x))
            if i < len(self.layers) - 1:
                layer(x, rows[-1], checkpoint, out=x)
        return rows

    def forward(self, x: Tensor, node: Node[list[Stored]]) -> Tensor:
        return answers(node, partial(self._read, x))

    def _read(self, x: Tensor, rows: list[Stored]) -> Tensor:
        for layer, stored in zip(self.layers, rows, strict=True):
            x = layer(x, stored, _nothing)
        return self.head(self.norm(x))


class TabICLNetwork(Module):
    """For classes, or for quantiles when there are none."""

    def __init__(self, classes: int) -> None:
        super().__init__()
        self.row_embedding = RowEmbedding(classes)
        self.icl_block = RowReading(classes)

    def fit(
        self, x: Tensor, labels: Tensor, classes: int, checkpoint: Checkpoint
    ) -> Cache:
        """Of a context's rows [rows, columns], with their labels [rows]. Every class must
        be among them; 0 classes are numbers."""
        columns: list[Stored] = []
        x = self.row_embedding(x, labels, classes, columns, checkpoint)
        return Cache(columns, self.icl_block.fit(x, labels, classes, checkpoint))

    def forward(self, x: Tensor, cache: Cache) -> Tensor:
        """The outputs [..., rows, outputs] of rows [..., rows, columns]."""
        classes = cache.tree.classes
        x = self.row_embedding(x, None, classes, cache.columns, _nothing)
        return self.icl_block(x, cache.tree)


def _nothing() -> None:
    pass


def grow[Rows](
    x: Tensor, labels: Tensor, classes: int, store: Callable[[Tensor, Tensor], Rows]
) -> Node[Rows]:
    """A tree for more classes than there are outputs: each of its nodes stores the rows of
    its own classes. Labels are 0 to `classes`, which is 0 for numbers."""
    if classes <= CLASSES:
        return Node(classes, store(x, labels))
    sizes = _groups(classes)
    group = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))[labels]
    node = Node(classes, store(x, group))
    first = 0
    for i, size in enumerate(sizes):
        own = group == i
        node.children.append(
            Node(size, None)
            if size == 1
            else grow(x[own], labels[own] - first, size, store)
        )
        first += size
    return node


def answers[Rows](node: Node[Rows], read: Callable[[Rows], Tensor]) -> Tensor:
    """The outputs, or with a tree the logarithm of each class' probability, times the
    temperature that the recipe divides by. `read` gives the outputs for a node's rows."""
    if not node.children:
        assert node.rows is not None
        return read(node.rows)
    return _chances(node, read) * TEMPERATURE


def _chances[Rows](node: Node[Rows], read: Callable[[Rows], Tensor]) -> Tensor:
    assert node.rows is not None
    out = read(node.rows)[..., : len(node.children) or node.classes]
    out = (out / TEMPERATURE).log_softmax(dim=-1)
    if not node.children:
        return out
    chances = []
    for i, child in enumerate(node.children):
        chance = out[..., i : i + 1]
        if child.rows is not None:
            chance = _chances(child, read) + chance
        chances.append(chance)
    return torch.cat(chances, dim=-1)


def _bases(classes: int) -> list[int]:
    """Of the digits that number so many classes, each below `CLASSES`."""
    if classes <= CLASSES:
        return [CLASSES]
    count = math.ceil(math.log(classes) / math.log(CLASSES))
    base = min(math.ceil(classes ** (1 / count)), CLASSES)
    bases = [base] * count
    for i in range(count):
        if math.prod(bases) >= classes:
            break
        bases[i] = min(base + 1, CLASSES)
    return bases


def by_digit(labels: Tensor, classes: int) -> Tensor:
    """[digits, ...]: labels as the cells embed them, of which there is one digit for up to
    `CLASSES`."""
    digits = []
    for base in reversed(_bases(classes)):
        digits.append(labels % base)
        labels = labels // base
    return torch.stack(digits[::-1])


def _groups(classes: int) -> list[int]:
    """The sizes of the groups that a node chooses between, of neighboring classes."""
    count = min(math.ceil(classes / CLASSES), CLASSES)
    size, larger = divmod(classes, count)
    return [size + (i < larger) for i in range(count)]


def download(task: Task) -> str:
    kind = "classifier" if task is Task.CLASSIFICATION else "regressor"
    return hf_hub_download(REPO, f"tabicl-{kind}-v2-20260212.ckpt", revision=REVISION)


def load(task: Task) -> TabICLNetwork:
    classified = task is Task.CLASSIFICATION
    path = download(task)
    # Mapped, since the loops copy the large weights into another layout. The originals, which
    # PyTorch needs for more classes than outputs, are then the file's pages: the system can
    # drop them when memory is short, and several servers share them.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    weights = checkpoint["state_dict"]
    weights = rename(weights, _NAMES)
    if classified:
        # A linear layer of a class' indicator, as an embedding.
        for name in ("row_embedding.labels", "icl_block.labels"):
            bias = weights.pop(f"{name}.bias")
            weights[f"{name}.weight"] = weights[f"{name}.weight"].t() + bias
    with without_values():
        network = TabICLNetwork(CLASSES if classified else 0)
    network.load_state_dict(weights, assign=True)
    return network.eval()
