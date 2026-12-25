"""Predict a range for each row, not just one number.

Start a server first:
    uv run --no-sync python -m crake.server --model kumo-tabular-small
"""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from crake import CrakeRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = CrakeRegressor().fit(X_train, y_train)
low, median, high = model.predict_quantiles(X_test, quantiles=(0.05, 0.5, 0.95)).T

for i in range(5):
    print(
        f"{low[i]:5.0f} to {high[i]:3.0f}, median {median[i]:3.0f}, true {y_test[i]:3.0f}"
    )
inside = ((low <= y_test) & (y_test <= high)).mean()
print(f"{inside:.0%} of {len(y_test)} true values lie in their 90% range")
