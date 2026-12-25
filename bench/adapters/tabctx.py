import numpy as np
from tabctx import ContextCacheManager, TabctxEngine
from tabctx.batching import CoalescingPredictor
from tabctx.memory import A100_40GB_TABICL_CALIBRATION, PowerLawMemoryEstimator


def load(model, rows, estimators):
    if model == "tabicl-v2":
        from tabctx.backends.tabicl import TabICLBackend

        if estimators != 8:
            raise SystemExit("tabctx always runs TabICL with 8 estimators")
        backend = TabICLBackend(device="cpu")
    else:
        from tabctx.backends.tabdpt import TabDPTBackend

        # Its default context_size subsamples tables above 2,048 rows.
        backend = TabDPTBackend(device="cpu", context_size=rows, n_ensembles=estimators)
    backend.warmup()
    return Tabctx(backend)


class Tabctx:
    def __init__(self, backend):
        # Room for every context: admission control is not what is measured here.
        self._engine = TabctxEngine(
            backend=backend,
            cache=ContextCacheManager(capacity_bytes=2**40),
            estimator=PowerLawMemoryEstimator(A100_40GB_TABICL_CALIBRATION),
        )
        self._predictor = CoalescingPredictor(self._engine)

    def fit(self, key, x, y):
        self._engine.fit(x, y, task="classification", dataset_id=str(key))

    def predict(self, key, x):
        out = self._predictor.predict(str(key), x, return_proba=True)
        return out.classes, np.asarray(out.probabilities)
