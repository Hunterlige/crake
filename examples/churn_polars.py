"""Classify a polars table that has text and missing values.

Start a server first:
    uv run --no-sync python -m crake.server --model kumo-tabular-small
"""

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from crake import CrakeClassifier


def customers(rows: int, seed: int) -> pl.DataFrame:
    """Made-up customers: free plans and short tenures leave more often."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["free", "pro", "team"], rows)
    months = rng.exponential(24, rows).round(1)
    score = 1.5 * (plan == "free") - months / 20 + rng.normal(0, 0.5, rows)
    return pl.DataFrame(
        {"plan": plan, "months": months, "churned": score > 0}
    ).with_columns(
        plan=pl.when(pl.Series(rng.random(rows) > 0.1)).then("plan"),
        churned=pl.when("churned").then(pl.lit("yes")).otherwise(pl.lit("no")),
    )


train, new = customers(1000, seed=0), customers(200, seed=1)

clf = CrakeClassifier()  # The server at $CRAKE_BASE_URL, else http://127.0.0.1:8000
clf.fit(train.drop("churned"), train["churned"])
probabilities = clf.predict_proba(new.drop("churned"))

leaving = probabilities[:, list(clf.classes_).index("yes")]
print(new.with_columns(p_leaving=pl.Series(leaving).round(3)).head())
print(
    f"ROC AUC on new customers: {roc_auc_score(new['churned'] == 'yes', leaving):.3f}"
)
