import threading


class LibraryAdapter:
    """A model library behind one lock, since none of them is safe to call from two threads.

    Weights are shared between contexts and every context stays fitted, which is the best
    a caller gets without a serving engine.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._fitted = {}

    def fit(self, key, x, y):
        with self._lock:
            self._fitted[key] = self._fit(x, y)

    def predict(self, key, x):
        with self._lock:
            return self._predict(self._fitted[key], x)

    def _fit(self, x, y):
        raise NotImplementedError

    def _predict(self, fitted, x, /):
        raise NotImplementedError


def with_shared_weights(estimator):
    # Not copy.copy: TabICL drops its network when copied that way.
    clone = object.__new__(type(estimator))
    clone.__dict__.update(estimator.__dict__)
    clone._load_model = lambda: None
    return clone
