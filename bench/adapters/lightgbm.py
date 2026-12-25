# This file hides the library of the same name from pyright.
# pyright: reportAttributeAccessIssue=false

import lightgbm as lgb
import numpy as np

from .trees import FOLDS, MAX_ROUNDS, PATIENCE, SEED, THREADS, BoostedTrees, log_uniform

BASE = {
    "objective": "binary",
    "metric": "binary_logloss",
    "num_threads": THREADS,
    "seed": SEED,
    "verbosity": -1,
}
SHALLOW = {"max_depth": 3, "num_leaves": 8, "learning_rate": 0.1}


def load(model, rows, estimators):
    return LightGBM(model)


class LightGBM(BoostedTrees):
    shallow = SHALLOW

    def _sample(self, rng):
        return {
            "learning_rate": log_uniform(rng, 0.02, 0.3),
            "num_leaves": round(log_uniform(rng, 4, 128)),
            "min_data_in_leaf": round(log_uniform(rng, 5, 100)),
            "bagging_fraction": rng.uniform(0.5, 1),
            "bagging_freq": 1,
            "feature_fraction": rng.uniform(0.4, 1),
            "lambda_l2": log_uniform(rng, 0.1, 20),
        }

    def _losses(self, x, codes, params):
        history = lgb.cv(
            BASE | params,
            # Read again for each setting, since some of them change how it is binned.
            lgb.Dataset(x, codes),
            MAX_ROUNDS,
            nfold=FOLDS,
            stratified=True,
            seed=SEED,
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
        return np.asarray(history["valid binary_logloss-mean"]).tolist()

    def _train(self, x, codes, params, rounds):
        return lgb.train(BASE | params, lgb.Dataset(x, codes), rounds)

    def _probability(self, booster, x):
        return booster.predict(x, num_threads=THREADS)
