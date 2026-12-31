"""Calls that a GPU repeats without the CPU.

A network's pass over a small table is hundreds of kernels that each take the GPU a few
microseconds, and Python and PyTorch some 15 to launch. CUDA can record them all in a graph
and launch that at once. A graph runs the same kernels on the same memory, so it gives the
same answers, but it is for one shape, and for one context where it reads one.
"""

from collections import OrderedDict, deque
from collections.abc import Callable, Hashable, Sequence
from threading import Lock
from typing import NamedTuple
from weakref import WeakSet

import torch
from torch import Tensor

_CALLS_BEFORE = 2
"""How many calls of a kind run as they are before the next one is recorded. Recording takes
as long as two or three of them."""
_CALLS_AFTER_FULL = 100
"""How many more run as they are if the GPU had no room for a recording."""
_MOST_COUNTED = 1024
"""Of how many kinds of calls the number is kept."""

_all: "WeakSet[Graphs]" = WeakSet()

type Call = Callable[[Sequence[Tensor]], Sequence[Tensor]]


class _Graph(NamedTuple):
    graph: torch.cuda.CUDAGraph
    inputs: list[Tensor]
    joined: list[Tensor]
    """The outputs, all of one type in one piece."""
    places: list[tuple[int, int, torch.Size]]
    """In which of these each output is, from where on, and its shape."""


class Graphs:
    """Of calls on one stream: the first that asks, other than the default one, which CUDA
    can't record. Their memory is shared, so they must run one after another. Calls on other
    streams run as they are."""

    def __init__(self, most: int) -> None:
        self._most = most
        self._lock = Lock()
        self._stream: torch.cuda.Stream | None = None
        self._anchor: torch.cuda.CUDAGraph | None = None
        """Nearly empty, and keeps the shared memory when all others are gone."""
        self._graphs: OrderedDict[Hashable, _Graph] = OrderedDict()
        self._calls: OrderedDict[Hashable, int] = OrderedDict()
        self._gone: deque[Hashable] = deque()
        _all.add(self)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._graphs

    def __len__(self) -> int:
        return len(self._graphs)

    def able(self) -> bool:
        """Whether calls on the current stream can be recorded."""
        stream = torch.cuda.current_stream()
        if self._stream is None:
            return stream != torch.cuda.default_stream(stream.device)
        return stream == self._stream

    def forget(self, key: Hashable) -> None:
        """Soon. From any thread and at any time, as when a context is collected."""
        self._gone.append(key)

    def clear(self, device: torch.device) -> None:
        """Lets go of all memory, if it is this GPU's."""
        with self._lock:
            if self._stream is None or self._stream.device != device:
                return
            self._stream.synchronize()
            self._graphs.clear()
            self._calls.clear()
            self._anchor = None

    def __call__(
        self,
        key: Hashable,
        inputs: Sequence[Tensor],
        call: Call,
        unrecorded: Call | None = None,
    ) -> list[Tensor]:
        """What `call(inputs)` returns. Calls of the same key must differ in nothing but the
        inputs' numbers, and may not wait for the GPU. As long as there is no graph,
        `unrecorded` is called instead if it is given."""
        with self._lock:
            if self._replays(key) and self._record(key, inputs, call):
                return self._replayed(key, inputs)
        return [*(unrecorded or call)(inputs)]

    def _replays(self, key: Hashable) -> bool:
        while self._gone:
            gone = self._gone.popleft()
            self._graphs.pop(gone, None)
            self._calls.pop(gone, None)
        if not self.able():
            return False
        if key in self._graphs:
            return True
        calls = self._calls.pop(key, 0)
        if calls >= _CALLS_BEFORE:
            return True
        self._calls[key] = calls + 1
        if len(self._calls) > _MOST_COUNTED:
            self._calls.popitem(last=False)
        return False

    def _record(self, key: Hashable, inputs: Sequence[Tensor], call: Call) -> bool:
        """Unless there is a graph. Returns whether there is one now: it takes memory of its
        own, and without that the call may still find room."""
        if key in self._graphs:
            return True
        while len(self._graphs) >= self._most:
            self._graphs.popitem(last=False)
        try:
            self._graphs[key] = self._recorded(inputs, call)
        except torch.OutOfMemoryError:
            self._calls[key] = _CALLS_BEFORE - _CALLS_AFTER_FULL
            return False
        return True

    def _replayed(self, key: Hashable, inputs: Sequence[Tensor]) -> list[Tensor]:
        graph = self._graphs[key]
        self._graphs.move_to_end(key)
        for ours, given in zip(graph.inputs, inputs, strict=True):
            ours.copy_(given, non_blocking=True)
        graph.graph.replay()
        # The next replay overwrites them.
        joined = [each.clone() for each in graph.joined]
        return [
            joined[i][start : start + shape.numel()].view(shape)
            for i, start, shape in graph.places
        ]

    def _recorded(self, inputs: Sequence[Tensor], call: Call) -> _Graph:
        self._stream = torch.cuda.current_stream()
        if self._anchor is None:
            self._anchor = torch.cuda.CUDAGraph()
            self._anchor.capture_begin(capture_error_mode="thread_local")
            inputs[0].new_zeros(1)
            self._anchor.capture_end()
        ours = [each.clone() for each in inputs]
        graph = torch.cuda.CUDAGraph()
        # Other threads may go on using the GPU.
        graph.capture_begin(self._anchor.pool(), capture_error_mode="thread_local")
        try:
            joined, places = _join(call(ours))
        finally:
            graph.capture_end()
        return _Graph(graph, ours, joined, places)


def clear(device: torch.device) -> None:
    """Lets go of the memory of all graphs on a GPU, for when it is full."""
    for each in [*_all]:
        each.clear(device)


def _join(
    outs: Sequence[Tensor],
) -> tuple[list[Tensor], list[tuple[int, int, torch.Size]]]:
    """So that one copy takes them all."""
    by_type: dict[torch.dtype, list[Tensor]] = {}
    places = []
    kinds = [*dict.fromkeys(out.dtype for out in outs)]
    for out in outs:
        before = by_type.setdefault(out.dtype, [])
        start = sum(each.numel() for each in before)
        places.append((kinds.index(out.dtype), start, out.shape))
        before.append(out.flatten())
    return [torch.cat(by_type[kind]) for kind in kinds], places
