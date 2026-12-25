import copy

import numpy as np
from tabdpt import TabDPTClassifier

from .common import LibraryAdapter


def load(model, rows, estimators):
    return TabDPT(estimators)


class TabDPT(LibraryAdapter):
    def __init__(self, estimators):
        super().__init__()
        self._estimators = estimators
        self._base = TabDPTClassifier(device="cpu", compile=False, verbose=False)

    def _fit(self, x, y):
        classes, codes = np.unique(y, return_inverse=True)
        # The scaler is fitted in place, so it can't be shared like the network is.
        estimator = copy.copy(self._base)
        estimator.scaler = copy.copy(self._base.scaler)
        estimator.fit(x, codes)
        return classes.tolist(), estimator

    def _predict(self, fitted, x):
        classes, estimator = fitted
        # The seed orders the columns even for one estimator, and without it they keep
        # their own order. The serving engines pass one, so their answers need it here too.
        return classes, estimator.ensemble_predict_proba(
            x, n_ensembles=self._estimators, seed=0
        )
