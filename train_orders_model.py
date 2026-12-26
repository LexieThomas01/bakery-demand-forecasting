"""
Practice model: predict how many dozens of customer orders (paid) come in each day.

This is a dry run of the whole pipeline while the handwritten leftover numbers are
still being typed in. It answers: do holidays, seasons and weather help predict
orders better than a simple "typical day for this weekday and month" guess?

How it handles your sales level changing over the years: the model predicts how
busy a day is COMPARED TO RECENT DAYS (for example 1.4 = 40% above the last 90
days' average), then multiplies by that recent average. That way it doesn't get
stuck at the higher sales level of earlier years.

Usage (same folder as daily_table_model.csv):
    py train_orders_model.py

IMPORTANT: it trains on 2023-2024 and tests on 2025. Leave 2026 alone. 2026 is the
final exam for the real model, so we never look at it while tuning anything.
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

# ------------------------------ EDIT ME ------------------------------
SRC = "daily_table_model.csv"
TRAIN_YEARS = [2023, 2024]
TEST_YEAR = 2025          # do NOT use 2026 here
LEVEL_DAYS = 90           # "recent level" = average of the previous 90 days
# ---------------------------------------------------------------------

df = pd.read_csv(SRC, parse_dates=["date"])
df = df[df["train_ok"] == 1].copy().sort_values("date").reset_index(drop=True)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["target"] = df["paid_regular_dozens"] + df["paid_mini_dozens"]

# Recent level: average orders over the previous LEVEL_DAYS days (only days BEFORE today)
level = (df.set_index("date")["target"]
           .rolling(f"{LEVEL_DAYS}D", closed="left", min_periods=10).mean())
df["level"] = level.values
df = df.dropna(subset=["level"])                 # the first couple of weeks have no history
df["ratio"] = df["target"] / df["level"]

SEASONS = ["spring_busy", "summer_break", "early_december", "bakery_birthday"]
flag_cols = [c for c in df.columns
             if (c.endswith("_day") and c != "day_of_week") or c.endswith("_lead")]
flag_cols += [c for c in SEASONS if c in df.columns]

train = df[df["year"].isin(TRAIN_YEARS)]
test = df[df["year"] == TEST_YEAR]
print(f"Training on {TRAIN_YEARS}: {len(train)} days.  Testing on {TEST_YEAR}: {len(test)} days.")
print(f"Average day has {test['target'].mean():.0f} dozens of customer orders.\n")


def make_X(d, cols, use_weather):
    X = pd.get_dummies(d["day_of_week"], prefix="dow", dtype=int)
    X = X.join(pd.get_dummies(d["month"], prefix="month", dtype=int))
    X = X.join(d[flag_cols])
    if use_weather:
        X = X.join(d[["temp_max_f", "precip_in"]])
    return X.reindex(columns=cols, fill_value=0) if cols is not None else X


def report(name, pred):
    mae = mean_absolute_error(test["target"], pred)
    bias = float(np.mean(pred - test["target"]))
    print(f"{name:44s} off by {mae:5.1f} dozens a day   (average error direction: {bias:+.1f})")
    return mae


def fit(use_weather):
    Xtr = make_X(train, None, use_weather)
    Xtr = Xtr.loc[:, Xtr.nunique() > 1]          # drop columns that never change
    Xte = make_X(test, list(Xtr.columns), use_weather)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                  random_state=0, n_jobs=-1)
    model.fit(Xtr, train["ratio"])
    return model, Xte, model.predict(Xte) * test["level"].values


# Simplest possible guess: the typical day for this weekday and month in the training years
typical = train.groupby(["day_of_week", "month"])["target"].median()
fallback = train.groupby("day_of_week")["target"].median()
base_pred = np.array([typical.get((d, m), fallback[d])
                      for d, m in zip(test["day_of_week"], test["month"])])
base_mae = report("1. Simple guess (weekday + month)", base_pred)

_, _, pred_cal = fit(False)
mae_cal = report("2. Model: weekday, month, holidays, seasons", pred_cal)
model, Xte, pred = fit(True)
mae_all = report("3. Same + weather", pred)

print(f"\nThe model beats the simple guess by {base_mae - mae_cal:.1f} dozens a day.")
print(f"Adding weather changes it by a further {mae_cal - mae_all:+.1f} dozens a day "
      "(positive = weather helped).")


# What matters most in the model that includes weather?
def scorer(est, X, y):
    lvl = test["level"].values
    return -mean_absolute_error(y * lvl, est.predict(X) * lvl)


imp = permutation_importance(model, Xte, test["ratio"], n_repeats=8, random_state=0,
                             scoring=scorer, n_jobs=1)
imp = pd.Series(imp.importances_mean, index=Xte.columns).sort_values(ascending=False)
print("\nWhat the model leaned on most (how much worse it gets if that column is scrambled):")
for name, val in imp.head(12).items():
    print(f"  {name:24s} +{val:4.1f} dozens")

# Chart for the test year
out = test[["date", "target"]].copy()
out["predicted"] = pred
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(out["date"], out["target"], label="Actual", linewidth=1)
ax.plot(out["date"], out["predicted"], label="Predicted", linewidth=1)
ax.set_title(f"Customer orders per day, {TEST_YEAR}: actual vs predicted (dozens)")
ax.legend()
fig.tight_layout()
fig.savefig("orders_forecast_test_year.png", dpi=120)
out.to_csv("orders_forecast_test_year.csv", index=False)
print("\nSaved orders_forecast_test_year.png and .csv")