import copy

import numpy as np
import pyarrow as pa
import torch
from sdm import TableTensor
from sdm.models import KumoTabular, TabICLv2

from .common import LibraryAdapter


def load(model, rows, estimators):
    return Sdm(model, estimators)


def table(x):
    names = [f"c{i}" for i in range(x.shape[1])]
    return TableTensor(
        columns={"numerical": names}, numerical=torch.from_numpy(x).float()
    )


class Sdm(LibraryAdapter):
    def __init__(self, model, estimators):
        super().__init__()
        self._estimators = estimators
        if model == "tabicl-v2":
            self._model = TabICLv2(task="classification", device="cpu")
        else:
            size = model.removeprefix("kumo-tabular-")
            self._model = KumoTabular(task="classification", size=size, device="cpu")

    def _fit(self, x, y):
        # A shallow copy shares the network and holds its own fitted context.
        model = copy.copy(self._model)
        target = TableTensor.from_arrow(pa.table({"y": y}), {"y": "categorical"})
        model.fit(
            table(x),
            target,
            num_estimators=self._estimators,
            estimator_batch_size=None,
            generator=torch.Generator().manual_seed(0),
        )
        return model

    def _predict(self, model, x):
        out = model.predict(table(x)).to_arrow()
        names = sorted(out.column_names)
        return names, np.stack([out.column(n).to_numpy() for n in names], axis=1)
