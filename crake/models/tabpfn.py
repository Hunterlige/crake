"""TabPFN-3.5 on Prior Labs' `tabpfn` package, whose weights are for non-commercial use.

The package preprocesses, runs the network and decodes. This module shares one network
between contexts, splits a fit into short steps, and reads all quantiles in one pass.
"""

# Adapted from TabPFN (Apache-2.0) and rewritten; see THIRD_PARTY_NOTICES.md.

import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import torch
import torch.nn.functional as F
from sklearn import config_context
from tabpfn import ModelSpecs, TabPFNClassifier, TabPFNRegressor
from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution
from tabpfn.architectures.tabpfn_v3_5 import (
    TabPFNV3p5Cache,
    TabPFNV3p5Config,
    get_cache_size,
)
from tabpfn.base import initialize_tabpfn_model
from tabpfn.constants import ModelVersion
from tabpfn.errors import TabPFNUserError
from tabpfn.inference import InferenceEngineExplicitKVCache
from tabpfn.model_loading import (
    ModelSource,
    _load_checkpoint_cached,
    download_model,
    prepend_cache_path,
)
from tabpfn.preprocessing.ensemble import (
    DEFAULT_N_ESTIMATORS,
    TabPFNEnsembleMember,
)
from torch.overrides import TorchFunctionMode

from crake.api import (
    QUANTILE_LEVELS,
    ClassificationResult,
    ColumnType,
    ContextSpec,
    CrakeError,
    InvalidRequestError,
    ModelInfo,
    RegressionResult,
    Task,
    TooLargeError,
)
from crake.backend import Checkpoint
from crake.tables import FeatureEncoder, classes_and_codes, floats, plain

# Rows decoded at once: a regression holds thousands of buckets for each.
DECODE_ROWS = 4096

# Scores (batch * heads * queries * keys) one attention call of a fit may compute, which
# took two busy cores of an M-series Mac some 30 ms.
ATTENTION_SCORES = 2**26
# From this many queries on, torch's CPU attention uses its largest blocks. Shorter calls
# are slower.
MIN_QUERIES = 768

# No category has this code, so to the package it is a value the fit did not have.
UNSEEN = -1.0


def download(model_id: str) -> list[str]:
    """Into the package's cache directory, if the operator has accepted Prior Labs' terms.
    Never opens a browser."""
    os.environ["TABPFN_NO_BROWSER"] = "1"
    name = ModelSource.get_v3_5().default_filename
    path = prepend_cache_path(name)
    result = download_model(
        Path(path), version=ModelVersion.V3_5, which="regressor", model_name=name
    )
    if result != "ok":
        raise _no_weights(model_id, path, result[0]) from result[0]
    return [path]


def load(model_id: str) -> "TabPFNBackend":
    """Load the weights from the package's cache directory, or download them there as
    `download` does."""
    os.environ["TABPFN_NO_BROWSER"] = "1"
    path = prepend_cache_path(ModelSource.get_v3_5().default_filename)
    try:
        # As a regressor, since that also reads the bucket borders. The network has
        # both heads.
        networks, configs, borders, inference_config = initialize_tabpfn_model(
            path, "regressor"
        )
    except Exception as e:
        raise _no_weights(model_id, path, e) from e
    # It would keep a second copy of the weights.
    _load_checkpoint_cached.cache_clear()
    return TabPFNBackend(
        model_id, ModelSpecs(networks[0], configs[0], inference_config, borders)
    )


def _no_weights(model_id: str, path: str, why: Exception) -> CrakeError:
    return CrakeError(
        f"cannot load {model_id}: {why}\n\n"
        f"Its weights are not in {path}, or cannot be read. To install them, accept"
        " Prior Labs' license at https://ux.priorlabs.ai, then run `crake download"
        f" {model_id}` with TABPFN_TOKEN set to your API key, or put the file there"
        " yourself. TABPFN_MODEL_CACHE_DIR selects another directory."
    )


@dataclass(frozen=True, eq=False)
class FittedTabPFN:
    encoder: FeatureEncoder
    estimator: TabPFNClassifier | TabPFNRegressor
    classes: tuple[str, ...]
    """Empty for a regression."""
    nbytes: int


class TabPFNBackend:
    def __init__(self, model_id: str, specs: ModelSpecs) -> None:
        config = specs.inference_config
        if config.REGRESSION_READOUT != "default":
            raise CrakeError(
                f"{model_id} needs the unsupported readout {config.REGRESSION_READOUT}"
            )
        specs.model.float()
        self._specs = specs
        self._device = next(specs.model.parameters()).device
        n_estimators = config.N_ESTIMATORS
        # The limits the package enforces: MAX_CPU_SAMPLES is its `cpu_sample_limit`,
        # 5,000 for this model, and the others come with the weights.
        self.info = ModelInfo(
            id=model_id,
            tasks=frozenset({Task.CLASSIFICATION, Task.REGRESSION}),
            default_num_estimators=(
                DEFAULT_N_ESTIMATORS if n_estimators == "auto" else n_estimators
            ),
            max_context_rows=min(config.MAX_CPU_SAMPLES, config.MAX_NUMBER_OF_SAMPLES),
            max_features=config.MAX_NUMBER_OF_FEATURES,
        )

    def least_nbytes(self, spec: ContextSpec) -> int:
        config = self._specs.architecture_config
        assert isinstance(config, TabPFNV3p5Config)
        # Estimators that draw rows hold fewer, and a constant value needs no network.
        if self._specs.inference_config.SUBSAMPLE_SAMPLES is not None:
            return 0
        classes = spec.task is Task.CLASSIFICATION
        if not classes:
            y = floats(spec.target, spec.rows.column(spec.target))
            if (y == y[0]).all():
                return 0
        return (spec.num_estimators or self.info.default_num_estimators) * (
            get_cache_size(
                n_train=spec.rows.num_rows,
                n_features=0,  # The package drops some columns and adds others.
                model_config=config,
                task_type="multiclass" if classes else "regression",
                base_dtype=torch.float32,
                kv_cache_precision="auto",
            )
        )

    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> FittedTabPFN:
        if not 0 <= spec.seed < 2**32:
            raise InvalidRequestError("seed must be between 0 and 2**32 - 1")

        encoder, categorical = self._encoder(spec)
        checkpoint()
        x = _encode(encoder, spec.rows)
        target = spec.rows.column(spec.target)
        options: dict[str, Any] = {
            "model_path": self._specs,
            "device": self._device,
            "n_estimators": spec.num_estimators or "auto",
            # By default the package takes bfloat16 on CPUs that are fast at it, such as
            # AMD's Zen 4. That moves answers by 1e-3, and some of its calls then fail.
            "inference_precision": torch.float32,
            "random_state": spec.seed,
            "categorical_features_indices": categorical,
            # `_encoder` has applied this limit already.
            "inference_config": {"MAX_UNIQUE_FOR_CATEGORICAL_FEATURES": len(x) + 1},
            # Only plans the ensemble; `_CachedEngine` then does the work.
            "fit_mode": "low_memory",
        }
        classes: tuple[str, ...] = ()
        if spec.task is Task.CLASSIFICATION:
            classes, y = classes_and_codes(spec.target, target)
            limit = self._specs.inference_config.MAX_NUMBER_OF_CLASSES
            if len(classes) > limit:
                raise TooLargeError(
                    f"{len(classes)} classes exceed {self.info.id}'s limit of {limit}"
                )
            estimator = TabPFNClassifier(**options)
        else:
            y = floats(spec.target, target)
            with np.errstate(over="ignore", invalid="ignore"):
                overflows = not np.isfinite(y.std())
            # The package names infinite and missing values itself, but fails on these.
            if overflows and np.isfinite(y).all():
                raise InvalidRequestError(
                    f"the values in {spec.target!r} are too large; rescale them"
                )
            estimator = TabPFNRegressor(**options)

        try:
            with (
                torch.inference_mode(),
                config_context(transform_output="default"),
                _Checkpoints(checkpoint),
            ):
                estimator.fit(x, y)
                # A constant target needs no network.
                if hasattr(estimator, "executor_"):
                    _cache_context(estimator)
        except TabPFNUserError as e:
            raise InvalidRequestError(str(e)) from e
        return FittedTabPFN(
            encoder=encoder,
            estimator=estimator,
            classes=classes,
            nbytes=encoder.nbytes + _nbytes(estimator, shared=self._specs),
        )

    def _encoder(self, spec: ContextSpec) -> tuple[FeatureEncoder, list[int]]:
        """The encoder, and the columns the package shall treat as categorical.

        The package reads a category column of many distinct numbers, or numbers spelled
        out, as numerical. It would do so for any codes, so that is decided here, where
        the values are known.
        """
        encoder = FeatureEncoder.fit(spec)
        limit = self._specs.inference_config.MAX_UNIQUE_FOR_CATEGORICAL_FEATURES
        features = dict(spec.features)
        categorical = []
        for i, name in enumerate(features):
            if name not in encoder.categories:
                continue
            values = encoder.categories[name]
            distinct = len(values) + bool(plain(spec.rows.column(name)).null_count)
            if distinct <= limit or not _all_numbers(values):
                categorical.append(i)
            elif not _is_text(values.type):
                features[name] = ColumnType.NUMERICAL
        if features != dict(spec.features):
            encoder = FeatureEncoder.fit(replace(spec, features=features))
        return encoder, categorical

    def predict(
        self, fitted: FittedTabPFN, rows: pa.Table
    ) -> ClassificationResult | RegressionResult:
        x = _encode(fitted.encoder, rows)
        estimator = fitted.estimator
        try:
            with torch.inference_mode():
                if isinstance(estimator, TabPFNClassifier):
                    return ClassificationResult(
                        classes=fitted.classes,
                        probabilities=estimator.predict_proba(x).astype(np.float32),
                    )
                blocks = [
                    _quantiles_and_mean(estimator, x[start : start + DECODE_ROWS])
                    for start in range(0, max(len(x), 1), DECODE_ROWS)
                ]
                values, means = map(np.concatenate, zip(*blocks, strict=True))
                return RegressionResult(
                    levels=QUANTILE_LEVELS, values=values, means=means
                )
        except TabPFNUserError as e:
            raise InvalidRequestError(str(e)) from e


class _Checkpoints(TorchFunctionMode):
    """Calls the checkpoint before every torch operation of a fit, and splits long
    attention calls to call it in between.

    Torch keeps a mode per thread, so a predict beside the fit runs without it.
    """

    def __init__(self, checkpoint: Checkpoint) -> None:
        super().__init__()
        self._checkpoint = checkpoint

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Sequence[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        self._checkpoint()
        if func is F.scaled_dot_product_attention:
            return self._attend(*args, **kwargs or {})
        return func(*args, **kwargs or {})

    def _attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **options: Any
    ) -> torch.Tensor:
        batch, heads, queries, _ = q.shape
        per_query = heads * k.shape[-2]
        if batch * queries * per_query <= ATTENTION_SCORES:
            return F.scaled_dot_product_attention(q, k, v, **options)
        if batch > 1:
            size = max(1, ATTENTION_SCORES // (queries * per_query))
            pieces = zip(q.split(size), k.split(size), v.split(size), strict=True)
        else:
            size = max(MIN_QUERIES, ATTENTION_SCORES // per_query)
            pieces = ((piece, k, v) for piece in q.split(size, dim=2))
        outputs = []
        for piece in pieces:
            self._checkpoint()
            outputs.append(F.scaled_dot_product_attention(*piece, **options))
        return torch.cat(outputs, dim=0 if batch > 1 else 2)


class _CachedEngine(InferenceEngineExplicitKVCache):
    """The package's `fit_with_cache`, one estimator at a time.

    The package preprocesses all estimators and then builds their caches in one forward
    pass, which leaves long steps without a checkpoint. The caches are joined all the
    same, so predict still runs all estimators in one pass.
    """

    def _builds_member_by_member(
        self, X_train: np.ndarray, devices: Sequence[torch.device]
    ) -> bool:
        return True

    def _build_cache(
        self, *, members: Iterable[TabPFNEnsembleMember], **options: Any
    ) -> tuple[list[tuple[list[int], Any]], torch.device]:
        # Only estimators with the same number of rows and columns fit in one batch.
        groups: dict[object, list[tuple[int, TabPFNV3p5Cache]]] = {}
        for i, member in enumerate(members):
            [(_, cache)], _ = super()._build_cache(members=[member], **options)
            assert isinstance(cache, TabPFNV3p5Cache) and cache.inducing_hidden
            shape = (cache.train_shape, cache.inducing_hidden[0].shape)
            groups.setdefault(shape, []).append((i, cache))
        joined = [
            ([i for i, _ in group], TabPFNV3p5Cache.concatenate([c for _, c in group]))
            for group in groups.values()
        ]
        return joined, options["device"]


def _cache_context(estimator: TabPFNClassifier | TabPFNRegressor) -> None:
    plan: Any = estimator.executor_
    plan.ensemble_preprocessor.keep_fitted_cache = True
    estimator.executor_ = _CachedEngine(
        plan.X_train,
        plan.y_train,
        ensemble_preprocessor=plan.ensemble_preprocessor,
        models=estimator.models_,
        devices=estimator.devices_,
        dtype_byte_size=plan.dtype_byte_size,
        # The weights have the right type already. Told of it, the package would set them
        # all to it again before every predict: some 4 ms, and a fit may be reading them.
        force_inference_dtype=None,
        save_peak_mem=estimator.memory_saving_mode,
        autocast=estimator.use_autocast_,
        task_type=(
            "multiclass" if isinstance(estimator, TabPFNClassifier) else "regression"
        ),
        # The default rounds the cache to 8 bits, which changes the answers.
        kv_cache_precision="auto",
    )
    estimator.fit_mode = "fit_with_cache"


def _encode(encoder: FeatureEncoder, rows: pa.Table) -> npt.NDArray[np.float64]:
    """Like `encoder.encode`, but tells an unseen category from a missing one, as the
    package does."""
    x = encoder.encode(rows)
    for i, name in enumerate(encoder.features):
        if name in encoder.categories:
            missing = plain(rows.column(name)).is_null().to_numpy()
            x[np.isnan(x[:, i]) & ~missing, i] = UNSEEN
    return x


def _is_text(kind: pa.DataType) -> bool:
    return pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _all_numbers(values: pa.Array) -> bool:
    if pa.types.is_temporal(values.type):
        return False
    numbers = pd.to_numeric(values.to_numpy(zero_copy_only=False), errors="coerce")
    return not np.isnan(np.asarray(numbers, dtype=np.float64)).any()


def _quantiles_and_mean(
    estimator: TabPFNRegressor, x: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    output: Any = estimator.predict(x, output_type="full", quantiles=[])
    mean = np.asarray(output["mean"], dtype=np.float64)
    if estimator.is_constant_target_:
        return np.repeat(mean[:, None], len(QUANTILE_LEVELS), axis=1), mean
    z = _icdf(estimator.znorm_space_bardist_, output["logits"]).double().cpu().numpy()
    return z * estimator.y_train_std_ + estimator.y_train_mean_, mean


def _icdf(
    distribution: FullSupportBarDistribution, logits: torch.Tensor
) -> torch.Tensor:
    """`distribution.icdf` at every level, but summing the buckets only once."""
    probs = logits.softmax(-1)
    cumulative = probs.cumsum(-1)
    levels = torch.tensor(QUANTILE_LEVELS, dtype=logits.dtype, device=logits.device)
    levels = levels.expand(len(logits), -1).contiguous()
    last = distribution.num_bars - 1
    bucket = torch.searchsorted(cumulative, levels).clamp(max=last)
    before = torch.where(
        bucket == 0, 0.0, cumulative.gather(-1, (bucket - 1).clamp(min=0))
    )
    inside = ((levels - before) / probs.gather(-1, bucket)).clamp(0.0, 1.0)

    borders: torch.Tensor = distribution.get_buffer("borders")
    widths = distribution.bucket_widths
    values = borders[bucket] + widths[bucket] * inside
    # The outer buckets are half-normal tails.
    left = distribution.halfnormal_with_p_weight_before(widths[0])
    right = distribution.halfnormal_with_p_weight_before(widths[-1])
    values = torch.where(bucket == 0, borders[1] - left.icdf(1.0 - inside), values)
    return torch.where(bucket == last, borders[-2] + right.icdf(inside), values)


def _nbytes(root: object, *, shared: object) -> int:
    """The arrays and tensors `root` holds, without those `shared` holds too."""
    seen: set[int] = set()
    for _ in _buffers(shared, seen):
        pass
    return sum(_buffers(root, seen))


def _buffers(root: object, seen: set[int]) -> Iterator[int]:
    """The size of each buffer reachable from `root`, once."""
    pending = [root]
    while pending:
        value = pending.pop()
        while isinstance(value, np.ndarray) and isinstance(value.base, np.ndarray):
            value = value.base
        key = id(value)
        if isinstance(value, torch.Tensor):
            key = value.untyped_storage().data_ptr()
        if key in seen:
            continue
        seen.add(key)
        if isinstance(value, torch.Tensor):
            yield value.untyped_storage().nbytes()
        elif isinstance(value, np.ndarray):
            yield value.nbytes
        elif isinstance(value, dict):
            pending += value.values()
        elif isinstance(value, list | tuple | set):
            pending += value
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            pending += vars(value).values()
