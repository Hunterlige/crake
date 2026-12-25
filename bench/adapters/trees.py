import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

# Of one fit, because both libraries fit `adult` fastest on one: a search uses the others by
# running several fits at once. Of one predict, because LightGBM can crash when a predict
# asks for another number than a fit running beside it.
THREADS = 1
SEED = 0
DEFAULT_ROUNDS = 100
# The tuned variant: this many settings, each cross-validated with early stopping.
CANDIDATES = 20
FOLDS = 5
MAX_ROUNDS = 1000
PATIENCE = 50


class BoostedTrees(ABC):
    """Without the libraries' lock: predicts on a trained booster are thread-safe."""

    shallow: dict[str, Any]
    """Depth 3 and a learning rate of 0.1, as scikit-learn's gradient boosting has them."""

    def __init__(self, model):
        self._variant = model.partition("-")[2]
        self._workers = int(os.environ["OMP_NUM_THREADS"])
        self._fitted = {}

    def fit(self, key, x, y):
        classes, codes = np.unique(y, return_inverse=True)
        params, rounds = {}, DEFAULT_ROUNDS
        if self._variant == "shallow":
            params = self.shallow
        elif self._variant == "tuned":
            params, rounds = self._tune(x, codes)
        self._fitted[key] = classes.tolist(), self._train(x, codes, params, rounds)

    def predict(self, key, x):
        classes, booster = self._fitted[key]
        positive = self._probability(booster, x)
        return classes, np.stack([1 - positive, positive], axis=1)

    def _tune(self, x, codes):
        rng = np.random.default_rng(SEED)
        # The library's own settings compete too.
        candidates = [{}, *(self._sample(rng) for _ in range(CANDIDATES - 1))]
        with ThreadPoolExecutor(self._workers) as pool:
            curves = list(
                pool.map(lambda params: self._losses(x, codes, params), candidates)
            )
        best = min(range(CANDIDATES), key=lambda i: min(curves[i]))
        return candidates[best], int(np.argmin(curves[best])) + 1

    @abstractmethod
    def _sample(self, rng) -> dict[str, Any]:
        """Draws one setting to try."""

    @abstractmethod
    def _losses(self, x, codes, params) -> Sequence[float]:
        """The cross-validated log loss after each round."""

    @abstractmethod
    def _train(self, x, codes, params, rounds) -> Any: ...

    @abstractmethod
    def _probability(self, booster, x) -> np.ndarray:
        """Of the second class, for each row."""


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))
