from tabicl import TabICLClassifier

from .common import LibraryAdapter, with_shared_weights


def load(model, rows, estimators):
    return TabICL(estimators)


class TabICL(LibraryAdapter):
    def __init__(self, estimators):
        super().__init__()
        # kv_cache is off by default, which reruns the context on every predict.
        self._base = TabICLClassifier(
            n_estimators=estimators, kv_cache="kv", device="cpu"
        )
        self._base._load_model()

    def _fit(self, x, y):
        return with_shared_weights(self._base).fit(x, y)

    def _predict(self, estimator, x):
        return [str(c) for c in estimator.classes_], estimator.predict_proba(x)
