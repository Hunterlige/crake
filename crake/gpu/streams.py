"""How a GPU is shared by the predicts and a fit beside them.

A GPU runs what is queued in one stream in order. With a single stream for both, a predict
waited for all that a fit had queued, which can be seconds of work.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

import torch


class Streams:
    def __init__(self, device: torch.device) -> None:
        # Nothing makes a stream wait for the default one, which has loaded the weights.
        torch.cuda.synchronize(device)
        self._predicts, self._fits = _pair(device)

    def predicting(self) -> torch.cuda.StreamContext:
        """What runs in it must have reached the CPU by its end, as every answer has."""
        return torch.cuda.stream(self._predicts)

    @contextmanager
    def fitting(self) -> Iterator[None]:
        with torch.cuda.stream(self._fits):
            try:
                yield
            finally:
                # Predicts read what the fit made without waiting for its stream.
                self._fits.synchronize()


@cache
def _pair(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    """For predicts and for fits. All engines of a process share them, since PyTorch keeps 64
    MB for every stream that has multiplied matrices, for good."""
    # Kernels of the predicts start before those of a fit that wait at the same time. They
    # don't interrupt one that runs, but take over as its parts finish.
    return torch.cuda.Stream(device, priority=-1), torch.cuda.Stream(device)
