"""What `crake.models.recipe` does, for a network on a GPU.

Most of it is that module's own code, which runs where its table is. Here is what a GPU
wants done in another way: the copy of the table, and the search for Power's lambdas.
"""

import math
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Self

import numpy as np
import pyarrow as pa
import torch
from torch import Tensor

from crake.models import recipe
from crake.tables import FeatureEncoder

_STAGED = 1 << 20
"""Numbers in one of the page-locked pieces by which a table is copied to the GPU."""
_FEW = 1 << 14
"""With fewer numbers in all its tables, a query is prepared on the CPU: launching the steps
on a GPU takes longer."""
_STEPS, _TRUSTED = 60, 10
_SETTLED = 2e-5
"""A step of Newton's by so little leaves an error of about its square."""
_FLAT = 5e-6
"""Exponents are at least so far from 0."""
_TINY = 1e-4
"""Columns of smaller numbers only are left to the search."""


def read(encoder: FeatureEncoder, rows: pa.Table, device: torch.device) -> Tensor:
    """What `encoder.encode` reads, on the GPU and in float32.

    The columns are copied as Arrow has them, one after another, and the GPU transposes
    them. For large tables that takes a tenth of the time.
    """
    columns = encoder.columns(rows)
    count = rows.num_rows
    table = torch.empty(len(columns), count, device=device)
    at_once = max(1, _STAGED // max(1, count))
    for i in range(0, len(columns), at_once):
        some = columns[i : i + at_once]
        # PyTorch gives a piece's memory to another one only after its copy.
        staged = torch.empty(len(some), count, pin_memory=True)
        with np.errstate(over="ignore"):  # Infinite, as PyTorch makes them on the CPU.
            np.stack(some, out=staged.numpy(), casting="same_kind")
        table[i : i + at_once].copy_(staged, non_blocking=True)
    return table.mT.contiguous()


def moved(value: Any, device: torch.device) -> Any:
    """With all tensors in dataclasses and lists on the device."""
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [moved(each, device) for each in value]
    if is_dataclass(value) and not isinstance(value, type):
        held = {f.name: moved(getattr(value, f.name), device) for f in fields(value)}
        return replace(value, **held)
    return value


@dataclass(frozen=True, eq=False)
class Queries:
    """A recipe, both on the GPU and on the CPU."""

    large: recipe.Recipe
    small: recipe.Recipe

    @classmethod
    def of(cls, fitted: recipe.Recipe) -> Self:
        return cls(fitted, moved(fitted, torch.device("cpu")))

    def read(self, encoder: FeatureEncoder, rows: pa.Table) -> recipe.Matrix:
        """The table, where it is to be prepared."""
        tables = len(self.large.parts[0].warps)
        if rows.num_rows * len(encoder.features) * tables < _FEW:
            return encoder.encode(rows)
        return read(encoder, rows, self.large.orders.device)

    def inputs(self, matrix: recipe.Matrix) -> Tensor:
        """What the network reads, on the GPU: [estimators, rows, columns]."""
        if isinstance(matrix, Tensor):
            return self.large.inputs(matrix)
        return self.small.inputs(matrix).to(self.large.orders.device)


class Power(recipe.Power):
    """With lambdas by Newton's method, in some 10 steps instead of the 46 of a
    golden-section search, which launch hundreds of kernels.

    The likelihood has one maximum, since its logarithm is concave (SecureFedYJ,
    arXiv 2210.01639), and is so flat there that comparing likelihoods, as the search
    does, finds it to about 1e-7. Newton's method finds where the slope is 0.
    """

    @staticmethod
    def best_lambdas(x: Tensor, constant: Tensor, count: Tensor) -> Tensor:
        left, right = (b.masked_fill(constant, 1.0) for b in recipe.lambda_bounds(x))
        log, positive = x.abs().log1p_(), x >= 0
        largest = log.nan_to_num(nan=0.0).amax(-2, keepdim=True)
        if bool(((largest < _TINY) & ~constant).any()):
            # The derivatives below would be mostly rounding errors.
            return recipe.Power.best_lambdas(x, constant, count)
        jacobian = log.copysign(x).nansum(dim=-2, keepdim=True)
        lambdas = torch.ones_like(left).clamp_(left, right)
        last = torch.full_like(left, math.inf)
        for i in range(_STEPS):
            # Where an exponent is nearly 0, the derivatives are differences of nearly
            # equal numbers. A step from close by ends in the same place.
            for flat in (0, 2):
                lambdas = lambdas.where((lambdas - flat).abs() > _FLAT, flat + _FLAT)
            exponents = torch.where(positive, lambdas, 2 - lambdas)
            # The size of a transformed number, and its derivatives by the exponent.
            grown = (exponents * log).expm1_()
            y = grown / exponents
            grown.add_(1).mul_(log)
            first = (grown - y).div_(exponents)
            second = grown.mul_(log).sub_(first, alpha=2).div_(exponents)
            y, second = y.copysign_(x), second.copysign_(x)
            y -= y.nansum(-2, keepdim=True).div_(count)
            variance = y.square().nansum(-2, keepdim=True)
            ratio = (y * first).nansum(-2, keepdim=True).div_(variance)
            slope = jacobian - count * ratio
            first -= first.nansum(-2, keepdim=True).div_(count)
            bend = first.square_().add_(y.mul_(second)).nansum(-2, keepdim=True)
            bend = bend.div_(variance).sub_(2 * ratio.square()).mul_(count)

            rises = slope > 0
            left = torch.where(rises, lambdas, left)
            right = torch.where(rises, right, lambdas)
            step = slope / bend
            wanted = lambdas + step
            # Halving the interval where a step leaves it, and from some steps on also
            # where they do not shrink. Not for the rounding errors of a finished column.
            good = (bend > 0) & (left < wanted) & (wanted < right)
            if i >= _TRUSTED:
                good &= step.abs() <= last / 2
            good |= step.abs() < _SETTLED / 1e4
            new = torch.where(good, wanted, (left + right) / 2)
            last = (new - lambdas).abs()
            lambdas = new
            if bool((last < _SETTLED).all()):
                break
        return lambdas.masked_fill_(constant, 1.0)


WARPS = (None, Power, recipe.Robust, recipe.Rank)
