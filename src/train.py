"""
STEP 2 - TRAIN, TUNE AND COMPARE MODELS (monthly rent)
Run:  python src/train.py
In:   data/processed/rentals_clean.csv
Out:  models/challenger/catboost_model.cbm + metadata.json   <- the NEW model (challenger)
      reports/metrics.csv            <- the comparison table for your report
      reports/tuning_trials.csv      <- every hyperparameter combination tried
      reports/figures/*.png          <- charts for the report and slides

Then run:  python -m src.gate
The gate compares the challenger with the current champion (models/) and promotes it
only if it is better. The app and the API always use the champion in models/.
"""
from datetime import datetime, timezone
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
DATA = Path("data/processed/rentals_clean.csv")
# The train/test split is decided once, in prepare_data.py (column "split"),
# so cleaning and training always use exactly the same split.
MODELS, REPORTS, FIGS = Path("models"), Path("reports"), Path("reports/figures")
for p in (MODELS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

CAT = ["property_type", "district", "location", "furnishing"]
NUM = ["bedrooms", "bathrooms", "size_sqft", "land_perches",
       "has_ac", "has_parking", "has_pool", "has_gym", "has_hot_water", "has_garden"]
FEATURES = CAT + NUM
TARGET = "rent_const_feb2023"   # rent in constant Feb-2023 prices (CCPI-adjusted)

# ---------------------------------------------------------------- 1. Load + split
df = pd.read_csv(DATA, parse_dates=["posted"])
X = df[FEATURES].copy()
X[CAT] = X[CAT].astype(str)
y = np.log1p(df[TARGET])            # train on log(rent): rents are right-skewed

# TIME-BASED split: learn from older ads (Sep 2022 - Jan 2023), test on newer ads
# (Feb - Apr 2023) the model has never seen. More honest than a random split for prices.
is_test = df["split"] == "test"
X_train, X_test = X[~is_test].reset_index(drop=True), X[is_test].reset_index(drop=True)
y_train, y_test = y[~is_test].reset_index(drop=True), y[is_test].reset_index(drop=True)
print(f"Train: {len(X_train):,} ads | Test: {len(X_test):,} ads (later months)")


def evaluate(name, model, seconds):
    """Score on the TEST set, in rupees (undo the log first)."""
    pred = np.expm1(model.predict(X_test))
    true = np.expm1(y_test)
    return {
        "model": name,
        "MAE_LKR": mean_absolute_error(true, pred),
        "RMSE_LKR": np.sqrt(mean_squared_error(true, pred)),
        "MAPE_%": 100 * mean_absolute_percentage_error(true, pred),
        "R2": r2_score(true, pred),
        "train_seconds": seconds,
    }


def fit_and_score(name, model):
    t = time.time()
    model.fit(X_train, y_train)
    res = evaluate(name, model, time.time() - t)
    print(f"{name:<28} R2={res['R2']:.3f}  MAE=Rs {res['MAE_LKR']:,.0f}")
    return model, res


results = []

# ---------------------------------------------------------------- 2. Baselines
# Linear models need numbers only -> one-hot encode categories, scale numbers.
onehot = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ("num", StandardScaler(), NUM),
])
# Trees only need each category turned into an integer code.
ordinal = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
    ("num", "passthrough", NUM),
])

_, r = fit_and_score("Linear Regression (baseline)",
                     Pipeline([("prep", onehot), ("m", LinearRegression())]))
results.append(r)
_, r = fit_and_score("Decision Tree (baseline)",
                     Pipeline([("prep", ordinal),
                               ("m", DecisionTreeRegressor(max_depth=12, random_state=SEED))]))
results.append(r)

# ---------------------------------------------------------------- 3. Other ensembles
_, r = fit_and_score("Random Forest",
                     Pipeline([("prep", ordinal),
                               ("m", RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                           random_state=SEED))]))
results.append(r)
_, r = fit_and_score("LightGBM (default)",
                     Pipeline([("prep", ordinal),
                               ("m", LGBMRegressor(random_state=SEED, verbose=-1))]))
results.append(r)

# ---------------------------------------------------------------- 4. CatBoost default
_, r = fit_and_score("CatBoost (default)",
                     CatBoostRegressor(cat_features=CAT, random_seed=SEED, verbose=0))
results.append(r)

# ---------------------------------------------------------------- 5. Tune CatBoost
# Random search: try N_TRIALS random hyperparameter combinations. Each one is
# scored with 5-fold cross-validation on the TRAINING set only - the test set
# stays unseen, so the final test score is an honest estimate.
param_space = {
    "depth": [4, 6, 8, 10],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "iterations": [500, 1000, 1500],
    "l2_leaf_reg": [1, 3, 5, 10],
    "bagging_temperature": [0, 0.5, 1],
}
N_TRIALS, N_FOLDS = 5, 5   # first run: 5 trials. Final run: 20
folds = KFold(N_FOLDS, shuffle=True, random_state=SEED)
trials = []
t = time.time()
for i, params in enumerate(ParameterSampler(param_space, N_TRIALS, random_state=SEED), 1):
    fold_mae = []
    for tr_idx, va_idx in folds.split(X_train):
        m = CatBoostRegressor(cat_features=CAT, random_seed=SEED, verbose=0, **params)
        m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        fold_mae.append(mean_absolute_error(y_train.iloc[va_idx],
                                            m.predict(X_train.iloc[va_idx])))
    trials.append({**params, "cv_mae_log": np.mean(fold_mae), "cv_std": np.std(fold_mae)})
    print(f"  trial {i:>2}/{N_TRIALS}  CV MAE(log)={np.mean(fold_mae):.4f}  {params}")

trials = pd.DataFrame(trials).sort_values("cv_mae_log")
trials.to_csv(REPORTS / "tuning_trials.csv", index=False)       # evidence for the report
best_params = {k: trials.iloc[0][k] for k in param_space}
best_params = {k: (int(v) if float(v).is_integer() and k != "learning_rate" else float(v))
               for k, v in best_params.items()}

# Refit the best combination on the WHOLE training set, then test once.
best = CatBoostRegressor(cat_features=CAT, random_seed=SEED, verbose=0, **best_params)
best.fit(X_train, y_train)
res = evaluate("CatBoost (tuned)", best, time.time() - t)
results.append(res)
print(f"{'CatBoost (tuned)':<28} R2={res['R2']:.3f}  MAE=Rs {res['MAE_LKR']:,.0f}")
print("Best hyperparameters:", best_params)

# ---------------------------------------------------------------- 6. Save results
table = pd.DataFrame(results).round(3)
table.to_csv(REPORTS / "metrics.csv", index=False)
print("\n", table.to_string(index=False))

CHALLENGER = MODELS / "challenger"
CHALLENGER.mkdir(parents=True, exist_ok=True)
best.save_model(CHALLENGER / "catboost_model.cbm")

test_pred = np.expm1(best.predict(X_test))
test_true = np.expm1(y_test)
abs_pct_err = np.abs(test_pred - test_true) / test_true
metadata = {
    "features": FEATURES,
    "cat_features": CAT,
    "num_features": NUM,
    "options": {c: sorted(df[c].astype(str).unique().tolist()) for c in CAT},
    "locations_by_district": df.groupby("district")["location"].unique().apply(sorted).apply(list).to_dict(),
    "num_ranges": {c: [float(df[c].min()), float(df[c].median()), float(df[c].max())] for c in NUM},
    "data_period": f"{df['posted'].min():%b %Y} – {df['posted'].max():%b %Y}",
    "ccpi_factor_to_latest": float(df["rent_est_nov2026"].sum() / df["rent_const_feb2023"].sum()),
    "ccpi_latest_month": "November 2026",
    "test_mape_pct": float(100 * abs_pct_err.mean()),
    "test_median_ape_pct": float(100 * np.median(abs_pct_err)),
    "best_params": best_params,
    "n_rows": int(len(df)),
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "test_metrics": {k: float(res[k]) for k in ["MAE_LKR", "RMSE_LKR", "MAPE_%", "R2"]},
}
(CHALLENGER / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
print(f"\nChallenger saved to {CHALLENGER}/  ->  now run:  python -m src.gate")

# ---------------------------------------------------------------- 7. Figures
# (a) Model comparison
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(table["model"], table["R2"], color="#2a78d6")
ax.set_xlabel("R² on test set (higher is better)")
ax.set_xlim(0, 1)
ax.invert_yaxis()
for i, v in enumerate(table["R2"]):
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_title("Model comparison")
fig.tight_layout()
fig.savefig(FIGS / "model_comparison.png", dpi=150)

# (b) Actual vs predicted
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(test_true / 1e3, test_pred / 1e3, s=8, alpha=0.4, color="#2a78d6")
lim = [0, max(test_true.max(), test_pred.max()) / 1e3]
ax.plot(lim, lim, "--", color="#52514e", linewidth=1)
ax.set_xlabel("Actual rent, Feb-2023 prices (Rs thousand / month)")
ax.set_ylabel("Predicted rent, Feb-2023 prices (Rs thousand / month)")
ax.set_title("Tuned CatBoost: actual vs predicted")
fig.tight_layout()
fig.savefig(FIGS / "actual_vs_predicted.png", dpi=150)

# (c) Feature importance
imp = pd.Series(best.get_feature_importance(), index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp.index, imp.values, color="#2a78d6")
ax.set_xlabel("Importance (%)")
ax.set_title("What drives the predicted rent")
fig.tight_layout()
fig.savefig(FIGS / "feature_importance.png", dpi=150)

print("\nSaved model, metadata, metrics and figures.")
