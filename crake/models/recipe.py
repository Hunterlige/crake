"""What Kumo-Tabular and TabICL do around their networks: preparing a table for every
estimator, with statistics of the context, and turning outputs into answers.

The steps, their order and their random draws are those of sdm's recipes, so that a seed
gives the same inputs. `native/src/kumo_recipe.rs` prepares Kumo-Tabular's queries too.
"""

# Adapted from structured-data-models (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ContextSpec,
    InvalidRequestError,
    RegressionResult,
    Task,
)
from crake.tables import classes_and_codes, floats

_LIMIT = 100.0
_SATURATION = 3.0
_SIGMAS = 4.0
_KNOTS = 8192
_SEARCH_STEPS = 44
_COLUMNS_AT_ONCE = 32
"""Sorting takes many times a column's memory."""

Matrix = npt.NDArray[np.float64] | Tensor
"""What `FeatureEncoder.encode` returns, or the same on a GPU, in float32."""


class Warp(Protocol):
    """One of the ways in which estimators see numbers. Tables are [rows, columns], and
    statistics [1, columns]."""

    @classmethod
    def fit(cls, x: Tensor) -> Self: ...

    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True, eq=False)
class Power:
    """Yeo-Johnson's transform to a nearly normal distribution."""

    lambdas: Tensor
    mean: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, x: Tensor) -> Self:
        x, count = _finite(x)
        count.clamp_(min=1)
        mean = x.nansum(-2, keepdim=True).div_(count)
        constant = _is_constant(_variance(x, mean, count), mean, count)
        lambdas = cls.best_lambdas(x, constant, count)
        x = _yeo_johnson(x, lambdas)
        mean = x.nansum(-2, keepdim=True).div_(count)
        variance = _variance(x, mean, count)
        scale = variance.sqrt()
        scale[_is_constant(variance, mean, count)] = 1.0
        return cls(lambdas, mean, scale)

    @staticmethod
    def best_lambdas(x: Tensor, constant: Tensor, count: Tensor) -> Tensor:
        return _best_lambdas(x, constant, count)

    def __call__(self, x: Tensor) -> Tensor:
        most = torch.finfo(x.dtype).max
        x = _yeo_johnson(x, self.lambdas).sub_(self.mean).div_(self.scale)
        return x.clamp_(-most, most)


@dataclass(frozen=True, eq=False)
class Robust:
    """The distance from the median in quartile ranges, with an upper bound."""

    median: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, x: Tensor) -> Self:
        levels = x.new_tensor([0.25, 0.5, 0.75])
        x, _ = _finite(x)
        parts = x.split(_COLUMNS_AT_ONCE, dim=-1)
        lower, median, upper = torch.cat(
            [part.nanquantile(levels, dim=-2, keepdim=True) for part in parts], dim=-1
        )
        return cls(median, torch.where(lower == upper, 1.0, upper - lower))

    def __call__(self, x: Tensor) -> Tensor:
        limit = torch.finfo(x.dtype).max ** 0.5 / 2
        unit = x.sub(self.median).div_(self.scale).div_(_SATURATION)
        unit.clamp_(-limit, limit)
        return unit.square().add_(1).rsqrt_().mul_(unit).mul_(_SATURATION)


@dataclass(frozen=True, eq=False)
class Rank:
    """The normal quantile of a number's rank in the context."""

    knots: Tensor
    """[columns, knots]: values of the context, ascending."""
    ranks: Tensor
    """Between 0 and 1. Numbers between two knots are interpolated."""

    @classmethod
    def fit(cls, x: Tensor) -> Self:
        parts = [_knots(part.mT) for part in x.split(_COLUMNS_AT_ONCE, dim=-1)]
        return cls(torch.cat([k for k, _ in parts]), torch.cat([r for _, r in parts]))

    def __call__(self, x: Tensor) -> Tensor:
        return torch.special.ndtri(self._rank(x.mT.contiguous())).mT.where(
            ~x.isnan(), torch.nan
        )

    def _rank(self, x: Tensor) -> Tensor:
        knots, ranks = self.knots, self.ranks
        last = knots.shape[1] - 1
        if not last:
            return ranks.where(~knots.isnan(), torch.nan).expand_as(x)
        above = torch.searchsorted(knots, x, right=True).clamp(1, last)
        low, high = knots.gather(1, above - 1), knots.gather(1, above)
        distance = high - low
        flat = distance == 0
        share = (x - low).div_(distance.masked_fill_(flat, 1)).masked_fill_(flat, 0)
        rank = torch.lerp(ranks.gather(1, above - 1), ranks.gather(1, above), share)
        rank = torch.where(x <= knots[:, :1], ranks[:, :1], rank)
        return torch.where(x >= knots[:, -1:], ranks[:, -1:], rank)


@dataclass(frozen=True, eq=False)
class Columns:
    """Columns as a recipe reads them from the matrix of `FeatureEncoder`. The first ones
    may be of how often the context has the row's category."""

    features: Tensor
    """[columns]: their positions in the matrix."""
    missing: Tensor
    """[columns]: what replaces a missing value. NaN stays missing."""
    categorical: Tensor
    """[columns]"""
    counts: Tensor
    """[counting columns, categories + 1]: what replaces the category."""

    @classmethod
    def of(cls, features: Sequence[int], *, categorical: bool) -> Self:
        count = len(features)
        # Without a number in the context, a category is -1.
        missing = torch.full((count,), -1.0 if categorical else torch.nan)
        return cls(
            features=torch.tensor(features, dtype=torch.int64),
            missing=missing,
            categorical=torch.full((count,), categorical),
            counts=torch.empty(0, 0),
        )

    def __getitem__(self, kept: Tensor) -> "Columns":
        """Those at ascending positions."""
        return Columns(
            self.features[kept],
            self.missing[kept],
            self.categorical[kept],
            self.counts[kept[kept < len(self.counts)]],
        )

    def read(self, matrix: Matrix) -> Tensor:
        """A new table, in float32."""
        if isinstance(matrix, Tensor):
            x = matrix.index_select(1, self.features)
        else:
            # Not by indexing, which stores the columns one after another, and then sums
            # of them round differently from sdm's.
            x = torch.from_numpy(matrix.take(self.features.numpy(), axis=1)).float()
        x = torch.where(x.isnan(), self.missing, x)
        if counting := len(self.counts):
            slots = x[:, :counting].long()
            x[:, :counting] = self.counts.gather(1, slots.mT).mT
        return x


@dataclass(frozen=True, eq=False)
class Steps:
    """The steps for some of the features, fitted on a context: those that vary in it are
    standardized, warped in one way or another, and rid of outliers."""

    columns: Columns
    mean: Tensor
    scale: Tensor
    warps: Sequence[Warp | None]
    lower: Tensor
    """[warps, 1, columns]"""
    upper: Tensor

    @classmethod
    def fit(
        cls,
        matrix: Matrix,
        columns: Columns,
        warps: Sequence[type[Warp] | None],
        dtype: torch.dtype,
    ) -> Self | None:
        """None if no column varies."""
        x = columns.read(matrix).to(dtype)
        if len(x) > 1:
            varies = (x != x[:1]).any(dim=0) & ~x.isnan().all(dim=0)
            kept = varies.nonzero()[:, 0]
            columns, x = columns[kept], x[:, kept]
        if not x.shape[1]:
            return None
        mean, scale = standardization(x, eps=1e-6)
        x = x.sub_(mean).div_(scale).clamp_(-_LIMIT, _LIMIT)
        fitted = [None if warp is None else warp.fit(x) for warp in warps]
        bounds = [_bounds(x if warp is None else warp(x)) for warp in fitted]
        lower, upper = (torch.stack(each) for each in zip(*bounds, strict=True))
        return cls(columns, mean, scale, fitted, lower, upper)

    def tables(self, matrix: Matrix) -> Tensor:
        """[warps, rows, columns]"""
        x = self.columns.read(matrix).to(self.mean.dtype)
        x = x.sub_(self.mean).div_(self.scale).clamp_(-_LIMIT, _LIMIT)
        out = torch.empty(len(self.warps), *x.shape, device=x.device)
        for i, warp in enumerate(self.warps):
            warped = x if warp is None else warp(x)
            slack = warped.abs().log1p_()
            warped = torch.maximum(self.lower[i] - slack, warped)
            out[i] = torch.minimum(slack.add_(self.upper[i]), warped)
        return out


@dataclass(frozen=True, eq=False)
class Recipe:
    """The tables of E estimators. All see the same C columns, each in an order of its own,
    and one of a few tables, which differ in how the numbers are warped."""

    parts: Sequence[Steps]
    """Whose columns follow each other."""
    orders: Tensor
    """[E, C]: positions among the columns of all parts."""
    signs: Tensor | None
    """[E, 1, C]: 1 or -1, by which an estimator's columns are multiplied."""

    @property
    def categorical(self) -> Tensor:
        """[E, C]"""
        return torch.cat([p.columns.categorical for p in self.parts])[self.orders]

    def inputs(self, matrix: Matrix) -> Tensor:
        """The encoder's matrix as the network reads it: [E, rows, C]."""
        estimators, columns = self.orders.shape
        if not columns:
            return torch.empty(estimators, len(matrix), 0, device=self.orders.device)
        tables = torch.cat([part.tables(matrix) for part in self.parts], dim=-1)
        table = torch.arange(estimators, device=tables.device) % len(tables)
        order = (self.orders + table[:, None] * columns).flatten()
        x = tables.mT.flatten(0, 1)[order].unflatten(0, (estimators, columns))
        x = x.mT.contiguous()
        return x if self.signs is None else x.mul_(self.signs)


def shuffled(columns: int, estimators: int, generator: torch.Generator) -> Tensor:
    """[estimators, columns]: orders of the columns, in which the first so many estimators
    have different columns at every position."""
    base = torch.randperm(columns, generator=generator)
    row = torch.randperm(columns, generator=generator)
    return base[(torch.arange(estimators)[:, None] - row) % max(columns, 1)]


@dataclass(frozen=True, eq=False)
class Classes:
    """A classification's answer."""

    names: tuple[str, ...]
    positions: Tensor
    """[estimators, 1, classes]: the label by which an estimator knows each class."""
    temperature: float = 1.0
    codes: Tensor | None = None
    """[estimators, codes, 1, labels]: with more labels than outputs, the output that
    stands for the label in each code. The last one stands for all others."""

    @classmethod
    def shifted(
        cls,
        names: tuple[str, ...],
        estimators: int,
        generator: torch.Generator,
        *,
        temperature: float = 1.0,
    ) -> Self:
        """With the classes' order shifted for each estimator, by different offsets for as
        long as there are any."""
        count = len(names)
        offsets: list[int] = []
        while len(offsets) < estimators:
            offsets += (
                torch.randperm(count, generator=generator).tolist()
                if count > 1
                else [0]
            )
        shift = torch.tensor(offsets[:estimators])[:, None, None]
        return cls(names, (torch.arange(count) - shift) % count, temperature)

    def result(self, out: Tensor) -> ClassificationResult:
        """Of outputs [estimators or their codes, rows, outputs]."""
        estimators, _, classes = self.positions.shape
        scores = out
        if self.codes is not None:
            # A label's average over the codes that single it out.
            out = out.unflatten(0, (estimators, -1)).log_softmax(dim=-1)
            scores = out.gather(-1, self.codes.expand(*out.shape[:3], -1))
            singled = self.codes != out.shape[-1] - 1
            scores = scores.where(singled, 0).sum(dim=1) / singled.sum(dim=1)
        scores = scores.gather(-1, self.positions.expand(-1, out.shape[-2], classes))
        scores = scores.mean(dim=0) / self.temperature
        return ClassificationResult(
            classes=self.names, probabilities=_array(scores.softmax(dim=-1))
        )


@dataclass(frozen=True, eq=False)
class Numbers:
    """A regression's answer."""

    scale: Tensor
    """[estimators, 1, 1], negative where the estimator saw the target's negative."""
    mean: Tensor
    trimmed: float = 0.0
    """The share of estimators that is dropped at each end of a quantile's answers."""

    def result(self, out: Tensor) -> RegressionResult:
        """Of outputs [estimators, rows, quantiles]."""
        out = out.mul(self.scale).add_(self.mean).sort(dim=-1).values
        if cut := int(self.trimmed * len(out)):
            out = out.sort(dim=0).values[cut:-cut]
        values = out.mean(dim=0) if len(out) > 1 else out[0]
        return RegressionResult(levels=QUANTILE_LEVELS, values=_array(values.double()))


def _array(x: Tensor) -> npt.NDArray[Any]:
    if x.is_cuda:
        # Into page-locked memory, which PyTorch keeps for the next answer. New memory
        # takes 30 times as long for a regression's thousands of rows.
        x = torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x)
    return x.numpy()


def target(spec: ContextSpec) -> tuple[tuple[str, ...] | None, Tensor]:
    """The classes and each row's, or None and each row's number."""
    column = spec.rows.column(spec.target)
    if spec.task is Task.CLASSIFICATION:
        classes, codes = classes_and_codes(spec.target, column)
        return classes, torch.from_numpy(codes)
    # A copy, since the array may be read-only memory of the caller's table.
    values = torch.from_numpy(floats(spec.target, column).copy()).to(torch.float32)
    if not values.isfinite().all():
        raise InvalidRequestError(f"target {spec.target!r} holds non-finite numbers")
    return None, values


def standardization(x: Tensor, eps: float = 0.0) -> tuple[Tensor, Tensor]:
    """The mean and the standard deviation of finite values, to which `eps` is added. 0
    has a constant column divided by 1 instead."""
    x, count = _finite(x)
    mean = x.nansum(-2, keepdim=True).div_(count)
    mean.masked_fill_(mean.isnan(), 0.0)
    variance = _variance(x, mean, count)
    if not eps and x.dtype == torch.float32 and _lost(variance, x):
        # sdm takes such a target for a constant one.
        mean, scale = standardization(x.double())
        return mean.float(), scale.float().clamp_(min=torch.finfo(x.dtype).tiny)
    variance.masked_fill_(variance.isnan(), 0.0)
    scale = variance.sqrt()
    if eps:
        return mean, scale.add_(eps)
    scale[_is_constant(variance, mean, count)] = 1.0
    return mean, scale


def _bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    """So many standard deviations around the mean, without what is beyond such bounds."""
    finite = _is_finite(x)
    count = finite.sum(dim=-2, keepdim=True)
    known = x.masked_fill(~finite, torch.nan)
    mean = known.nansum(-2, keepdim=True).div_(count)
    mean.masked_fill_(mean.isnan(), 0.0)
    deviation = _variance(known, mean, (count - 1).clamp_(min=1)).sqrt().clamp(min=1e-6)
    kept = (x >= mean - _SIGMAS * deviation) & (x <= mean + _SIGMAS * deviation)
    kept &= finite
    count = kept.sum(dim=-2, keepdim=True)
    kept_mean = torch.where(kept, x, 0.0).sum(-2, keepdim=True)
    kept_mean /= count.clamp(min=1)
    squares = x.sub(kept_mean).masked_fill_(~kept, 0.0).square_()
    variance = squares.sum(-2, keepdim=True) / (count - 1).clamp(min=1)
    mean = torch.where(count > 0, kept_mean, mean)
    deviation = torch.where(count > 0, variance.sqrt().clamp(min=1e-6), deviation)
    return mean - _SIGMAS * deviation, mean + _SIGMAS * deviation


def _is_finite(x: Tensor) -> Tensor:
    return (x > -math.inf) & (x < math.inf)


def _finite(x: Tensor) -> tuple[Tensor, Tensor]:
    """A copy with NaN for infinities, and how many numbers each column has."""
    finite = _is_finite(x)
    return x.masked_fill(~finite, torch.nan), finite.sum(dim=-2, keepdim=True)


def _variance(x: Tensor, mean: Tensor, count: Tensor) -> Tensor:
    return x.sub(mean).square_().nansum(-2, keepdim=True).div_(count)


def _lost(variance: Tensor, x: Tensor) -> bool:
    """Whether numbers vary by so much or so little that their squares, or the sum of them,
    are not in the range of the type. For 60,000 rows of float32, that is from 1e17."""
    finfo = torch.finfo(variance.dtype)
    small = (variance < finfo.tiny) & (x != x[:1]).any(dim=-2, keepdim=True)
    return bool((small | ~(variance <= finfo.max)).any())


def _is_constant(variance: Tensor, mean: Tensor, count: Tensor) -> Tensor:
    """Up to rounding."""
    eps = torch.finfo(variance.dtype).eps
    return variance <= count * eps * variance + (count * mean * eps) ** 2


def _yeo_johnson(x: Tensor, lambdas: Tensor) -> Tensor:
    log, positive = x.abs().log1p_(), x >= 0
    out, exponents = torch.empty_like(x), torch.empty_like(x)
    return _yeo_johnson_into(out, x, lambdas, log, positive, exponents)


def _yeo_johnson_into(
    out: Tensor,
    x: Tensor,
    lambdas: Tensor,
    log: Tensor,
    positive: Tensor,
    exponents: Tensor,
) -> Tensor:
    eps = torch.finfo(x.dtype).eps
    others = 2 - lambdas
    torch.where(positive, lambdas, others, out=exponents)
    torch.mul(exponents, log, out=out).expm1_().div_(exponents)
    zero = torch.where(positive, lambdas.abs() < eps, others.abs() < eps)
    torch.where(zero, log, out, out=out)
    return out.copysign_(x)


def _best_lambdas(x: Tensor, constant: Tensor, count: Tensor) -> Tensor:
    """The likeliest ones, by a golden-section search of all columns at once."""
    left, right = (b.masked_fill(constant, 1.0) for b in lambda_bounds(x))
    log, positive = x.abs().log1p_(), x >= 0
    jacobian = log.copysign(x).nansum(dim=-2, keepdim=True)
    # Large, and reused by every step.
    out, exponents = torch.empty_like(x), torch.empty_like(x)
    tiny = torch.finfo(x.dtype).tiny

    def likelihood(lambdas: Tensor) -> Tensor:
        y = _yeo_johnson_into(out, x, lambdas, log, positive, exponents)
        mean = y.nansum(dim=-2, keepdim=True).div_(count)
        variance = y.sub_(mean).square_().nansum(dim=-2, keepdim=True).div_(count)
        valid = variance.isfinite() & (variance >= tiny)
        likely = variance.log_().mul_(-count / 2).add_((lambdas - 1) * jacobian)
        return likely.masked_fill_(~valid, -math.inf)

    golden = (math.sqrt(5) - 1) / 2
    span = (right - left).mul_(golden)
    low, high = right - span, left + span
    at_low, at_high = likelihood(low), likelihood(high)
    for _ in range(_SEARCH_STEPS):
        higher = at_low < at_high
        left = torch.where(higher, low, left)
        right = torch.where(higher, right, high)
        span = (right - left).mul_(golden)
        low, high = (
            torch.where(higher, high, right - span),
            torch.where(higher, left + span, low),
        )
        new = likelihood(torch.where(higher, high, low))
        at_low, at_high = (
            torch.where(higher, at_high, new),
            torch.where(higher, new, at_low),
        )
    return (left + right).div_(2).masked_fill_(constant, 1.0)


def lambda_bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    """Between which no transformed number overflows."""
    largest = x.abs().nan_to_num_(nan=0.0).amax(dim=-2, keepdim=True)
    log = (20 * largest).log1p()
    log = torch.where(largest == 0, 1.0, log)
    finfo = torch.finfo(x.dtype)
    log_eps = math.log(finfo.eps)
    lower = (math.log(finfo.tiny) - log_eps) / 2 / log
    upper = (math.log(finfo.max) + log_eps) / 2 / log

    negative = x < 0
    some = negative.any(dim=-2, keepdim=True)
    every = (negative | x.isnan()).all(dim=-2, keepdim=True)
    mixed_lower = torch.maximum(2 - upper, lower)
    mixed_upper = torch.minimum(2 - mixed_lower, upper)
    left = torch.where(every, 2 - upper, torch.where(some, mixed_lower, lower))
    right = torch.where(every, 2 - lower, torch.where(some, mixed_upper, upper))
    zero = largest == 0
    return torch.where(zero, 1.0, left), torch.where(zero, 1.0, right)


def _knots(x: Tensor) -> tuple[Tensor, Tensor]:
    """Values and ranks [columns, knots] of columns x [columns, rows]. A number's rank is
    the middle of those of its equals."""
    rows = x.shape[1]
    finite = _is_finite(x)
    count = finite.sum(dim=-1, keepdim=True)
    values = x.masked_fill(~finite, torch.inf).sort(dim=-1).values
    left = torch.searchsorted(values, values, right=False)
    right = torch.searchsorted(values, values, right=True)
    ranks = (left + right).to(x.dtype) / (2 * count.clamp_min(1))
    # The normal quantile of 1 is infinite.
    ranks.clamp_(max=1 - torch.finfo(x.dtype).eps)
    last = (count - 1).clamp_min(0)
    at = torch.arange(rows, device=x.device)
    if rows <= _KNOTS:
        positions = at.minimum(last)
    else:
        # Every distinct number if there are not too many, and otherwise those at evenly
        # spaced normal quantiles.
        distinct = (left == at).cumsum(dim=-1).sub_(1)
        different = distinct.gather(-1, last) + 1
        steps = torch.arange(_KNOTS, device=x.device)
        firsts = torch.searchsorted(distinct, steps.minimum(different - 1))
        ends = (
            torch.special.ndtri(ranks[:, :1]),
            torch.special.ndtri(ranks.gather(-1, last)),
        )
        spaced = ends[0].lerp(ends[1], steps.to(x.dtype) / (_KNOTS - 1))
        spaced = torch.special.ndtr(spaced)
        above = torch.searchsorted(ranks, spaced).minimum(last)
        below = (above - 1).clamp_(min=0)
        closer = spaced - ranks.gather(-1, below) < ranks.gather(-1, above) - spaced
        nearest = torch.where(closer, below, above)
        nearest[:, :1] = 0
        nearest[:, -1:] = last
        positions = torch.where(different <= _KNOTS, firsts, nearest)
    none = count == 0
    return (
        values.gather(-1, positions).masked_fill_(none, torch.nan),
        ranks.gather(-1, positions).masked_fill_(none, torch.nan),
    )
