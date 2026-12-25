# This file hides the library of the same name from pyright.
# pyright: reportAttributeAccessIssue=false

import xgboost as xgb

from .trees import FOLDS, MAX_ROUNDS, PATIENCE, SEED, THREADS, BoostedTrees, log_uniform

BASE = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "nthread": THREADS,
    "seed": SEED,
}
SHALLOW = {"max_depth": 3, "learning_rate": 0.1}


def load(model, rows, estimators):
    return XGBoost(model)


class XGBoost(BoostedTrees):
    shallow = SHALLOW

    def _sample(self, rng):
        return {
            "learning_rate": log_uniform(rng, 0.02, 0.3),
            "max_depth": int(rng.integers(2, 9)),
            "min_child_weight": log_uniform(rng, 1, 20),
            "subsample": rng.uniform(0.5, 1),
            "colsample_bytree": rng.uniform(0.4, 1),
            "reg_lambda": log_uniform(rng, 0.1, 20),
        }

    def _losses(self, x, codes, params):
        history = xgb.cv(
            BASE | params,
            xgb.DMatrix(x, codes, nthread=THREADS),
            MAX_ROUNDS,
            nfold=FOLDS,
            stratified=True,
            early_stopping_rounds=PATIENCE,
            as_pandas=False,
            seed=SEED,
        )
        return history["test-logloss-mean"]

    def _train(self, x, codes, params, rounds):
        data = xgb.QuantileDMatrix(x, codes, nthread=THREADS)
        return xgb.train(BASE | params, data, rounds)

    def _probability(self, booster, x):
        return booster.inplace_predict(x)
