"""Kumo-Tabular's predict on an NVIDIA GPU, in one of two ways.

Few rows go through one kernel of our own, `predict.cu`, since the launches of hundreds of
them would take many times as long as what they compute. Many rows go through the layers of
`crake.gpu.fit`, in half precision.
"""

import ctypes
import math
import weakref
from collections.abc import Sequence
from ctypes import c_float, c_int, c_void_p
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear

from crake.gpu import kernels
from crake.gpu.fit import Fit
from crake.gpu.graphs import Graphs
from crake.models.blocks import Stored, in_passes, turns
from crake.models.kumo_network import READOUTS, Cache

_THREADS = 512
"""Of a block, of which each of the GPU's processors runs one."""
_SHARED_BYTES = 88 << 10
"""How much memory each block has on its processor."""
_LOGITS = 8192
"""For how many pairs of a query and a key that has room."""
_TOKENS = 504
"""At most, in a row: the model's 500 features and the readouts."""
_CELLS_AT_ONCE = 1 << 19
"""How many go through the layers at once, as in a fit."""
_REPEATED = 1 << 15
"""Up to how many tokens a predict is recorded, once its context has been asked before. With
more, launching the kernels no longer takes most of the time."""
_LEAST = 32
"""Rows are filled up to this times a power of 2, so that a context has few graphs."""
_GRAPHS = 64


class Predict:
    def __init__(self, fit: Fit) -> None:
        self.fit = fit
        # Older GPUs can't fetch in advance, nor all have the memory.
        able = torch.cuda.get_device_capability(fit.device) >= (8, 0)
        with torch.cuda.device(fit.device), torch.inference_mode():
            self.few = _FewRows(fit.network) if able else None
        self.graphs = Graphs(_GRAPHS)

    def __call__(self, x: Tensor, cache: Cache) -> Tensor:
        """The outputs [passes, rows, outputs] of rows x [passes, rows, columns]."""
        if not x.shape[1]:
            [*_, last] = self.fit.network.icl_block.head
            assert isinstance(last, Linear)
            return torch.empty(len(x), 0, last.out_features, device=self.fit.device)
        with torch.cuda.device(self.fit.device):
            x = x.contiguous()
            few, key = self.few, self._key(x, cache)
            alone = math.inf if few is None else few.takes(x.shape[1], cache)
            if few is not None and alone < _launches(
                self.fit, replayed=key is not None
            ):
                return few(x, cache)
            faster = few if alone < _launches(self.fit) else None
            if key is not None:
                return self._repeated(x, cache, key, faster)
            if faster is not None:
                return faster(x, cache)
            parts = in_passes(x.to(self.fit.device), _CELLS_AT_ONCE)
            return torch.cat([_many_rows(self.fit, p, [cache]) for p in parts], dim=1)

    def _key(self, x: Tensor, cache: Cache) -> tuple[Any, int] | None:
        """Of the graph that answers so many rows, or None if there should be none."""
        passes, rows, columns = x.shape
        rows = _LEAST << (-(-rows // _LEAST) - 1).bit_length()
        if passes * rows * (READOUTS + columns) > _REPEATED or not self.graphs.able():
            return None
        # The graphs keep the reference itself, and so learn when the context is gone.
        return weakref.ref(cache, lambda gone: self.graphs.forget((gone, rows))), rows

    def _repeated(
        self,
        x: Tensor,
        cache: Cache,
        key: tuple[Any, int],
        unrecorded: "_FewRows | None",
    ) -> Tensor:
        _, rows = key
        mixed = bool(cache.categorical.any())
        count = x.shape[1]
        # Every row's answer is its own, so it does not matter what fills them up.
        x = F.pad(x, (0, 0, 0, rows - count)).to(self.fit.device)
        [out] = self.graphs(
            key,
            [x],
            lambda xs: [_many_rows(self.fit, xs[0], [cache], mixed)],
            unrecorded
            and (lambda xs: [unrecorded(xs[0][:, :count].contiguous(), cache)]),
        )
        return out[:, :count]

    def together(self, xs: Sequence[Tensor], caches: Sequence[Cache]) -> list[Tensor]:
        """What each cache's rows give alone, in one call. All must have as many columns, and
        some a row."""
        rows = max(x.shape[1] for x in xs)
        # Every row's answer is its own, so it does not matter what fills the others up.
        filled = [F.pad(x, (0, 0, 0, rows - x.shape[1])) for x in xs]
        with torch.cuda.device(self.fit.device):
            parts = in_passes(torch.cat(filled).to(self.fit.device), _CELLS_AT_ONCE)
            outs = torch.cat([_many_rows(self.fit, p, caches) for p in parts], dim=1)
        outs = outs.split([len(x) for x in xs])
        return [out[:, : x.shape[1]] for out, x in zip(outs, xs, strict=True)]

    def shares(self, queries: Sequence[tuple[Any, int]]) -> bool:
        """Whether one call about so many rows of each cache is faster than one after another.
        The factors are as in `_FewRows.takes`, for 2 to 32 contexts."""
        network = self.fit.network
        layers = len(network.icl_block.layers)
        launches = _launches(self.fit)
        alone = 0.0
        for cache, rows in queries:
            each = launches
            if self.few is not None:
                fixed = 6.5e-5 * layers * self.few.row_width
                each = min(each, fixed + self.few.takes(rows, cache))
            alone += each
        return launches + 0.028 * layers * len(queries) < alone


def _launches(fit: Fit, *, replayed: bool = False) -> float:
    """The milliseconds that `_many_rows` takes for few rows, nearly all for launches."""
    return (0.06 if replayed else 0.17) * (len(fit.columns) + len(fit.layers))


def _many_rows(
    fit: Fit, x: Tensor, caches: Sequence[Cache], mixed: bool | None = None
) -> Tensor:
    """Of the passes of one cache after those of another. `mixed` tells whether any column is
    categorical, or else the GPU is asked."""
    network, embedding = fit.network, fit.network.row_embedding
    [cache, *others], logs = caches, None
    if others:
        sizes = [_rows(c) for c in caches for _ in c.means]
        logs = torch.tensor(sizes).clamp_(min=1).log().to(x.device, non_blocking=True)
        logs = logs[:, None, None, None]
        categorical, means = (
            torch.cat(each)
            for each in zip(*((c.categorical, c.means) for c in caches), strict=True)
        )
        columns = [
            Stored(*(torch.cat(each) for each in zip(*layer, strict=True)))
            for layer in zip(*(c.columns for c in caches), strict=True)
        ]
        cache = Cache(categorical, means, columns)
    x = x.contiguous()
    passes, rows, columns = x.shape
    tokens = x.new_empty(rows, passes, READOUTS + columns, fit.width)
    tokens[:, :, :READOUTS] = embedding.readout_token
    cells = tokens[:, :, READOUTS:]
    if mixed is None:
        mixed = bool(cache.categorical.any())
    fit.embed(x, cache, cells, _nothing, mixed)
    turn = turns(embedding.inv_freq, tokens.shape[2])
    layers = zip(fit.columns, fit.rows, cache.columns, strict=True)
    for i, (column, row, stored) in enumerate(layers):
        column(cells, Stored(*(t.flatten(0, 1) for t in stored)))
        last = i == len(fit.rows) - 1
        row.across(tokens.flatten(0, 1), turn, READOUTS if last else None)
    x = embedding.norm(tokens[:, :, :READOUTS]).flatten(-2).transpose(0, 1)
    x = network.row_project(x).contiguous()
    normed = kernels.add_norm(x)
    for layer, *stored in zip(fit.layers, *(c.rows for c in caches), strict=True):
        normed = layer.read(x, normed, stored, logs)
    reading = network.icl_block
    return reading.head(reading.norm(x))


def _rows(cache: Cache) -> int:
    return cache.rows[0].keys.shape[1]


def _nothing() -> None:
    pass


class _Struct(ctypes.Structure):
    def set(self, **values: Any) -> None:
        for name, value in values.items():
            if isinstance(value, Tensor):
                value = value.data_ptr()
            setattr(self, name, value)


def _ints(names: str) -> list[tuple[str, Any]]:
    return [(name, c_int) for name in names.split()]


def _pointers(names: str) -> list[tuple[str, Any]]:
    return [(name, c_void_p) for name in names.split()]


class _Linear(_Struct):
    _fields_ = _pointers("weight bias")


def _linears(names: str) -> list[tuple[str, Any]]:
    return [(name, _Linear) for name in names.split()]


class _Column(_Struct):
    _fields_ = [*_linears("query out"), *_pointers("norm keys values")]


class _Row(_Struct):
    _fields_ = [*_linears("gate_up gate_down out"), ("head_scale", c_void_p)]


class _Layer(_Struct):
    _fields_ = _pointers("head_scale keys values")


class _Work(_Struct):
    _fields_ = [
        *_ints("kind layer options which inputs outputs x y residual unused"),
        ("linear", _Linear),
        ("norm", c_void_p),
    ]


_STEP, _COLUMNS, _ACROSS, _GATHER, _ROWS = range(5)
_NORMED, _ACTIVATED, _SHARES = 1, 2, 4
_CELLS, _ALL_TOKENS, _READOUT_TOKENS, _LINES = range(4)
_PLACES = [
    "state",
    "triples",
    "wide",
    "summands",
    "row",
    "next_row",
    "queries",
    "attended",
    "wide_row",
    "partial",
    "answer",
]
"""As in `predict.cu`, like all of the above."""


class _FewRows:
    """In single precision, but for the context's keys and values. The network is a
    `KumoNetwork`, of whose layers a type checker knows too little."""

    def __init__(self, network: Any) -> None:
        embedding, reading = network.row_embedding, network.icl_block
        self.width = embedding.channels
        first = reading.layers[0].attn
        self.row_width = first.channels
        self.stored_heads = reading.stored_heads
        self.sharing = first.heads // reading.stored_heads
        self.outputs = reading.head[2].out_features
        self.device = embedding.readout_token.device
        self.blocks = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        self.heads = embedding.row_blocks[0].attn.heads
        self.layers, self.row_layers = len(embedding.col_blocks), len(reading.layers)
        self.kept: list[Tensor] = []
        """Tensors to which the arguments point, and no one else."""
        self.args = self._arguments(network)
        module = kernels.compiled(
            Path(__file__).with_suffix(".cu").read_text(),
            self.device.index,
            WIDTH=self.width,
            HEADS=self.heads,
            LAYERS=self.layers,
            POINTS=len(embedding.col_blocks[0].inducing_points),
            ROW_HEADS=first.heads,
            ROW_CHANNELS=self.row_width // first.heads,
            STORED_HEADS=reading.stored_heads,
            ROW_LAYERS=self.row_layers,
            OUTPUTS=self.outputs,
            BLOCKS=self.blocks,
            THREADS=_THREADS,
            LOGITS=_LOGITS,
            SHARED_BYTES=_SHARED_BYTES,
        )
        self.one, self.some = (
            kernels.kernel(module, name) for name in ("predict_one", "predict_some")
        )
        for each in (self.one, self.some):
            kernels.check(
                kernels.driver().cuFuncSetAttribute(each, _MAX_SHARED, _SHARED_BYTES)
            )

    def _arguments(self, network: Any) -> Any:
        embedding, reading = network.row_embedding, network.icl_block

        class Args(_Struct):
            _fields_ = [
                *_ints("passes rows columns context groups chunks each works"),
                ("log_tokens", c_float),
                ("log_context", c_float),
                *_pointers("program x means categorical counters turns"),
                *_pointers("readout_token number_frequencies category_frequencies"),
                *_linears("number category"),
                *_pointers("missing readout_norm"),
                ("memory", c_void_p * len(_PLACES)),
                ("column_layers", _Column * len(embedding.col_blocks)),
                ("row_layers", _Row * len(embedding.row_blocks)),
                ("layers", _Layer * len(reading.layers)),
            ]

        args = Args()
        self.kept.append(torch.ones(2 * self.row_width, device=self.device))
        cells = embedding.cell_embedding
        angles = torch.arange(_TOKENS, device=self.device).float()[:, None]
        angles = angles * embedding.inv_freq
        turns = torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()
        self.kept.append(turns)
        args.set(
            turns=turns,
            readout_token=embedding.readout_token,
            number_frequencies=cells.num_freq,
            category_frequencies=cells.cat_freq,
            missing=cells.nan_lin.weight,
            readout_norm=embedding.norm.weight,
        )
        _point(args.number, cells.num_lin)
        _point(args.category, cells.cat_lin)
        for into, block in zip(args.column_layers, embedding.col_blocks, strict=True):
            _point(into.query, block.output_block.attn.qkv_lin, slice(self.width))
            _point(into.out, block.output_block.attn.out_lin)
            into.set(norm=block.output_block.query_norm.weight)
        for into, block in zip(args.row_layers, embedding.row_blocks, strict=True):
            scaling = block.attn.query_scaling
            into.set(head_scale=scaling.head_scale)
            _point(into.gate_up, scaling.gate[0])
            _point(into.gate_down, scaling.gate[2])
            _point(into.out, block.attn.out_lin)
        for into, block in zip(args.layers, reading.layers, strict=True):
            into.set(head_scale=block.attn.query_scaling.head_scale)
        works = self._program(network)
        program = torch.frombuffer(
            bytearray(b"".join(map(bytes, works))), dtype=torch.uint8
        )
        self.kept.append(program.to(self.device))
        args.set(works=len(works), program=self.kept[-1])
        return args

    def _program(self, network: Any) -> list[_Work]:
        embedding, reading = network.row_embedding, network.icl_block
        works: list[_Work] = []

        def work(kind: int, layer: int = 0) -> None:
            works.append(_Work(kind, layer))

        def step(
            layer: Any,
            which: int,
            x: str,
            y: str,
            *,
            residual: str | None = None,
            norm: Any = None,
            options: int = 0,
            part: slice = slice(None),
        ) -> None:
            each = _Work(_STEP, 0, options | (_NORMED if norm else 0), which)
            weight = layer.weight[part]
            each.set(
                inputs=weight.shape[1],
                outputs=weight.shape[0],
                x=_place(x),
                y=_place(y),
                residual=-1 if residual is None else _place(residual),
                norm=norm.weight if norm else self.kept[0],
            )
            each.linear.set(weight=weight, bias=layer.bias[part])
            works.append(each)

        def mlp(block: Any, which: int) -> None:
            step(
                block.mlp[1],
                which,
                "state",
                "wide",
                norm=block.mlp[0],
                options=_ACTIVATED | _SHARES,
            )
            step(
                block.mlp[3], which, "wide", "state", residual="state", options=_SHARES
            )

        for i, (column, row) in enumerate(
            zip(embedding.col_blocks, embedding.row_blocks, strict=True)
        ):
            last = i == len(embedding.row_blocks) - 1
            work(_COLUMNS, i)
            mlp(column.output_block, _CELLS)
            # With the norms before it, of which queries have another than keys and values.
            layer, norms = row.attn.qkv_lin, (row.query_norm, row.key_value_norm)
            parts = zip(
                layer.weight.split([self.width, 2 * self.width]), norms, strict=True
            )
            weight = torch.cat([part * norm.weight for part, norm in parts])
            self.kept.append(weight)
            step(layer, _ALL_TOKENS, "state", "triples", options=_NORMED)
            works[-1].linear.set(weight=weight)
            work(_ACROSS, i)
            mlp(row, _READOUT_TOKENS if last else _ALL_TOKENS)
        work(_GATHER)
        x = "row"
        if isinstance(network.row_project, Linear):
            x = "next_row"
            step(network.row_project, _LINES, "row", x)
        for i, block in enumerate(reading.layers):
            step(
                block.attn.qkv_lin,
                _LINES,
                x,
                "queries",
                norm=block.query_norm,
                part=slice(self.row_width),
            )
            work(_ROWS, i)
            step(block.attn.out_lin, _LINES, "attended", x, residual=x)
            step(
                block.mlp[1],
                _LINES,
                x,
                "wide_row",
                norm=block.mlp[0],
                options=_ACTIVATED,
            )
            step(block.mlp[3], _LINES, "wide_row", x, residual=x)
        step(
            reading.head[0],
            _LINES,
            x,
            "wide_row",
            norm=reading.norm,
            options=_ACTIVATED,
        )
        step(reading.head[2], _LINES, "wide_row", "answer")
        return works

    def takes(self, rows: int, cache: Cache) -> float:
        """Milliseconds for so many rows, more than for none. The factors were measured on
        an H100 for 1 to 64 rows, 5 to 400 columns, contexts of 1,000 to 50,000 rows and all
        sizes of the network."""
        passes, _, columns = cache.means.shape
        items, context = passes * rows, _rows(cache)
        reads = passes * self._groups(rows, items) * self.stored_heads * context
        by_token = 5.5e-6 * items * (READOUTS + columns) * self.layers * self.width
        by_row = items * 3.5e-9 * self.row_width**2 + 3e-7 * reads
        return by_token + by_row * self.row_layers

    def _groups(self, rows: int, items: int) -> int:
        """Heads that read the same keys do so together, and with some rows also those: into
        how many groups the rows of a pass are split."""
        return -(-rows // (self._vectors(items) // self.sharing))

    def _vectors(self, items: int) -> int:
        return self.sharing if items == 1 else 8

    def __call__(self, x: Tensor, cache: Cache) -> Tensor:
        """The outputs of rows x [passes, rows, columns]."""
        passes, rows, columns = x.shape
        x = x.to(self.device)
        items, tokens = passes * rows, columns + READOUTS
        context = cache.rows[0].keys.shape[1]
        vectors, groups = self._vectors(items), self._groups(rows, items)
        heads = passes * groups * self.stored_heads
        each = max(64, -(-context // max(1, self.blocks // heads)))
        each = min(_LOGITS // vectors, each)
        chunks = -(-context // each)
        sizes = {
            "state": items * tokens * self.width,
            "triples": items * tokens * 3 * self.width,
            "wide": items * tokens * 2 * self.width,
            "summands": items * tokens * self.heads * self.width,
            "row": items * READOUTS * self.width,
            "next_row": items * self.row_width,
            "queries": items * self.row_width,
            "attended": items * self.row_width,
            "wide_row": items * 2 * self.row_width,
            "partial": heads * chunks * vectors * 66,
            "answer": items * self.outputs,
        }
        memory = torch.empty(sum(sizes.values()), device=self.device)
        parts = dict(zip(sizes, memory.split([*sizes.values()]), strict=True))
        # Held until the launch, or another thread's tensor could take its memory before.
        counters = torch.zeros(1 + heads, dtype=torch.int32, device=self.device)
        # A copy, or threads that predict at once would change each other's, and blocks that
        # disagree on the work wait for each other forever.
        args = type(self.args).from_buffer_copy(self.args)
        args.set(
            passes=passes,
            rows=rows,
            columns=columns,
            context=context,
            groups=groups,
            chunks=chunks,
            each=each,
            x=x,
            means=cache.means,
            categorical=cache.categorical,
            counters=counters,
            log_tokens=math.log(tokens),
            log_context=math.log(context),
        )
        args.memory[:] = [parts[name].data_ptr() for name in _PLACES]
        for layers, stored in (
            (args.column_layers, cache.columns),
            (args.layers, cache.rows),
        ):
            for layer, (keys, values) in zip(layers, stored, strict=True):
                layer.set(keys=keys, values=values)
        _launch_together(self.one if items == 1 else self.some, self.blocks, args)
        return parts["answer"].view(passes, rows, self.outputs)


def _place(name: str) -> int:
    return _PLACES.index(name)


def _point(into: _Linear, layer: Any, part: slice = slice(None)) -> None:
    into.set(weight=layer.weight[part], bias=layer.bias[part])


def _launch_together(kernel: c_void_p, blocks: int, args: ctypes.Structure) -> None:
    """On the current stream. The driver sees to it that all blocks run at once, as they wait
    for each other."""
    pointer = c_void_p(ctypes.addressof(args))
    stream = c_void_p(torch.cuda.current_stream().cuda_stream)
    size = (blocks, 1, 1, _THREADS, 1, 1, _SHARED_BYTES)
    kernels.check(
        kernels.driver().cuLaunchCooperativeKernel(
            kernel, *size, stream, ctypes.byref(pointer)
        )
    )


_MAX_SHARED = 8
"""The driver's CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES."""
