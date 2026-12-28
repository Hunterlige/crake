"""How models' weights get into memory, and how they lie there."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch.overrides import TorchFunctionMode


class _NoInit(TorchFunctionMode):
    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Sequence[type],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if getattr(func, "__module__", None) == "torch.nn.init":
            return kwargs["tensor"] if "tensor" in kwargs else args[0]
        return func(*args, **kwargs)


@contextmanager
def without_values() -> Iterator[None]:
    """Modules made inside have parameters with shapes only, for a checkpoint to replace.

    The meta device alone does that too, but PyTorch then checks the random numbers it does
    not draw, for which it imports SymPy: some 0.8 seconds and 70 MiB.
    """
    with torch.device("meta"), _NoInit():
        yield


def store_by_column(model: torch.nn.Module) -> None:
    """Store the weight of every linear layer column by column, with its shape and values.

    PyTorch stores weights by row, and hands BLAS a product with their transpose, which
    Apple's then repacks on every call. For few rows that takes longer than the product.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            weight = module.weight.detach().mT.contiguous().mT
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
