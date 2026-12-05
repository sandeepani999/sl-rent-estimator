"""
STEP 2 - TRAIN, TUNE, COMPARE AND SELECT MODELS (model v2, monthly rent)
Run:  python -m src.train                      (full run: 20 tuning trials per model)
      $env:N_TRIALS=2; python -m src.train     (quick check of the whole pipeline)
In:   data/processed/rentals_clean.csv, test_outliers.csv, ad_text.csv (local only)
Out:  models/challenger/model.joblib + metadata.json   <- the NEW model (challenger)
      reports/metrics.csv          test scores of every model (the comparison table)
      reports/tuning_trials.csv    every hyperparameter combination tried, with CV scores
      reports/model_selection.csv  CV scores of the deployable candidates
      reports/significance.csv     paired-bootstrap confidence intervals of MAE differences
      reports/sensitivity.csv      test MAE with / without the rent-per-sqft filter
      reports/figures/*.png
Then run:  python -m src.gate      (promotes the challenger only if it beats the champion)

HOW MODELS ARE CHOSEN (no peeking at the test set)
  * Tuning and selection use CHRONOLOGICAL cross-validation inside the training months:
      train Sep-Oct -> validate Nov | Sep-Nov -> Dec | Sep-Dec -> Jan
    Like real use, a model is always scored on ads posted AFTER the ones it learned from.
  * RF, LightGBM and CatBoost get the SAME budget: N_TRIALS random combinations, same folds.
  * The test months (Feb-Apr 2023) are used ONCE, after every choice has been made.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import CAT, FULL, LABELS, NUM, STRUCTURED, TEXT_SCORE
from src.models import (Ensemble, TextModel, for_catboost, for_lightgbm, make_catboost,
                        make_lightgbm, predict_member)

SEED = 42
N_TRIALS = int(os.environ.get("N_TRIALS", 20))
CV_MONTHS = ["2022-11", "2022-12", "2023-01"]     # each is validated on, trained on all before it
MAX_ROUNDS, EARLY_STOP = 3000, 100                # boosting: stop when validation MAE stalls
N_BOOT = 2000
TARGET = "rent_const_feb2023"                     # rent in constant Feb-2023 prices (CCPI)

DATA = Path("data/processed")
MODELS, REPORTS, FIGS = Path("models"), Path("reports"), Path("reports/figures")
CHALLENGER = MODELS / "challenger"
V1 = MODELS / "archive" / "v1"                    # previous champion, for comparison
for p in (CHALLENGER, FIGS):
    p.mkdir(parents=True, exist_ok=True)

SPACES = {   # random search spaces (each model gets N_TRIALS draws)
    "random_forest": {"n_estimators": [300], "max_depth": [None, 12, 20, 30],
                      "min_samples_leaf": [1, 2, 4, 8], "max_features": [0.3, 0.5, 0.7, 1.0]},
    "lightgbm": {"learning_rate": [0.02, 0.05, 0.1], "num_leaves": [15, 31, 63, 127],
                 "min_child_samples": [5, 10, 20, 40], "subsample": [0.7, 0.85, 1.0],
                 "colsample_bytree": [0.5, 0.7, 0.9, 1.0], "reg_lambda": [0, 1, 5, 10],
                 "min_data_per_group": [20, 50, 100], "cat_smooth": [1, 10, 30]},
    "catboost": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.06, 0.1],
                 "l2_leaf_reg": [1, 3, 5, 10], "bagging_temperature": [0, 0.5, 1],
                 "random_strength": [0.5, 1, 2]},
}
NAMES = {"random_forest": "Random Forest", "lightgbm": "LightGBM", "catboost": "CatBoost"}

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(DATA / "rentals_clean.csv", parse_dates=["posted"])
outliers = pd.read_csv(DATA / "test_outliers.csv", parse_dates=["posted"])
text = pd.read_csv(DATA / "ad_text.csv").set_index("row_id")["text"].fillna("")
for d in (df, outliers):
    d["text"] = d["row_id"].map(text).fillna("")
    d["y"] = np.log1p(d[TARGET])                  # train on log(rent): rents are right-skewed
train = df[df["split"] == "train"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)
print(f"Train: {len(train):,} ads (Sep 2022 - Jan 2023) | Test: {len(test):,} ads (Feb - Apr 2023)")


# ---------------------------------------------------------------- helpers
def rupee_metrics(y_log, p_log) -> dict:
    """Scores in rupees (the log is undone first)."""
    true, pred = np.expm1(y_log), np.expm1(p_log)
    ape = np.abs(pred - true) / true
    return {"MAE_LKR": mean_absolute_error(true, pred),
            "RMSE_LKR": float(np.sqrt(mean_squared_error(true, pred))),
            "MAPE_%": 100 * float(ape.mean()), "median_APE_%": 100 * float(np.median(ape)),
            "R2": r2_score(true, pred)}


def mae(y_log, p_log) -> float:
    return mean_absolute_error(np.expm1(y_log), np.expm1(p_log))


def add_text_score(fit_rows: pd.DataFrame, apply_to: list):
    """Stacking without leakage.
    fit_rows: each row gets an OUT-OF-FOLD text score (5 folds: the TF-IDF+Ridge that scores
              a row never saw that row's rent).
    apply_to: scored by a text model fitted on all fit_rows (they are later in time)."""
    fit_rows = fit_rows.copy()
    oof = np.zeros(len(fit_rows))
    for tr_i, va_i in KFold(5, shuffle=True, random_state=SEED).split(fit_rows):
        tm = TextModel(SEED).fit(fit_rows["text"].iloc[tr_i], fit_rows["y"].iloc[tr_i])
        oof[va_i] = tm.score(fit_rows["text"].iloc[va_i])
    fit_rows[TEXT_SCORE] = oof
    full = TextModel(SEED).fit(fit_rows["text"], fit_rows["y"])
    scored = []
    for d in apply_to:
        d = d.copy()
        d[TEXT_SCORE] = full.score(d["text"])
        scored.append(d)
    return fit_rows, scored, full


def tree_prep(features):
    """RF / decision tree: categories -> integer codes, numbers unchanged."""
    cats = [c for c in CAT if c in features]
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
        ("num", "passthrough", [c for c in features if c not in cats])])


def fit(kind, params, X, y, X_val=None, y_val=None, rounds=None):
    """Fit one model. Boosting models use early stopping when a validation set is given and
    return the best number of rounds; otherwise they use `rounds`."""
    if kind == "random_forest":
        m = Pipeline([("prep", tree_prep(list(X.columns))),
                      ("m", RandomForestRegressor(random_state=SEED, n_jobs=-1, **params))])
        return m.fit(for_catboost(X), y), None
    if kind == "lightgbm":
        m = make_lightgbm({**params, "metric": "l1", "n_estimators": rounds or MAX_ROUNDS}, SEED)
        if X_val is None:
            return m.fit(for_lightgbm(X), y), rounds
        m.fit(for_lightgbm(X), y, eval_X=(for_lightgbm(X_val),), eval_y=(y_val,),
              callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        return m, int(m.best_iteration_)
    cats = [c for c in CAT if c in X.columns]
    m = make_catboost({**params, "iterations": rounds or MAX_ROUNDS, "eval_metric": "MAE",
                       "cat_features": cats}, SEED)
    if X_val is None:
        return m.fit(for_catboost(X), y), rounds
    m.fit(for_catboost(X), y, eval_set=(for_catboost(X_val), y_val),
          early_stopping_rounds=EARLY_STOP, use_best_model=True)
    return m, int(m.get_best_iteration()) + 1


def predict(kind, model, X):
    return model.predict(for_catboost(X)) if kind == "random_forest" else predict_member(kind, model, X)


# ---------------------------------------------------------------- 2. Chronological CV folds
print("\nBuilding chronological CV folds (with out-of-fold text scores)...")
folds = []
for month in CV_MONTHS:
    tr, (va,), _ = add_text_score(train[train["posted_month"] < month],
                                  [train[train["posted_month"] == month]])
    folds.append((month, tr, va))
    print(f"  validate {month}: train {len(tr):,} ads -> validate {len(va):,} ads")


def run_cv(kind, params, features):
    """Score one setting on every fold. Returns mean MAE, per-fold MAE, rounds, predictions."""
    maes, rounds, preds = [], [], []
    for _, tr, va in folds:
        m, r = fit(kind, params, tr[features], tr["y"], va[features], va["y"])
        p = predict(kind, m, va[features])
        maes.append(mae(va["y"], p))
        rounds.append(r)
        preds.append(p)
    return float(np.mean(maes)), maes, rounds, preds


# ---------------------------------------------------------------- 3. Tune (same budget for all)
trials, best = [], {}
for kind, space in SPACES.items():
    print(f"\nTuning {NAMES[kind]}: {N_TRIALS} trials x {len(folds)} chronological folds")
    for i, params in enumerate(ParameterSampler(space, N_TRIALS, random_state=SEED), 1):
        t = time.time()
        cv, fold_maes, rounds, preds = run_cv(kind, params, FULL)
        trials.append({"model": NAMES[kind], "trial": i, "cv_mae_lkr": cv,
                       **{f"mae_{m}": v for (m, _, _), v in zip(folds, fold_maes, strict=True)},
                       "best_rounds": rounds if rounds[0] else "", "seconds": time.time() - t,
                       "params": json.dumps(params)})
        print(f"  {i:>2}/{N_TRIALS}  CV MAE Rs {cv:,.0f}  ({time.time() - t:.0f}s)  {params}")
        if kind not in best or cv < best[kind]["cv"]:
            best[kind] = {"params": params, "cv": cv, "rounds": rounds, "preds": preds}
pd.DataFrame(trials).round(1).to_csv(REPORTS / "tuning_trials.csv", index=False)

# Structured mode (no description): same tuned settings, scored on the same folds
best_struct = {}
for kind in ["lightgbm", "catboost"]:
    cv, _, rounds, preds = run_cv(kind, best[kind]["params"], STRUCTURED)
    best_struct[kind] = {"params": best[kind]["params"], "cv": cv, "rounds": rounds, "preds": preds}


# ---------------------------------------------------------------- 4. Select the deployed model (CV only)
def candidates(b):
    """Deployable candidates (LightGBM/CatBoost: both have exact SHAP explanations).
    Returns {name: (cv_mae, per-fold predictions, weights, intercept)}."""
    pl, pc = b["lightgbm"]["preds"], b["catboost"]["preds"]
    ys = [va["y"].to_numpy() for _, _, va in folds]
    out = {
        "LightGBM": (b["lightgbm"]["cv"], pl, [1, 0], 0.0),
        "CatBoost": (b["catboost"]["cv"], pc, [0, 1], 0.0),
    }
    avg = [0.5 * a + 0.5 * c for a, c in zip(pl, pc, strict=True)]
    out["Average of LightGBM + CatBoost"] = (
        float(np.mean([mae(y, p) for y, p in zip(ys, avg, strict=True)])), avg, [0.5, 0.5], 0.0)
    # Stacking: a Ridge meta-model learns the weights. Scored leave-one-month-out, so the
    # weights that score a month were learned on the other months only.
    stack_preds = []
    for i in range(len(folds)):
        others = [j for j in range(len(folds)) if j != i]
        meta = Ridge(alpha=1.0).fit(np.column_stack([np.concatenate([pl[j] for j in others]),
                                                     np.concatenate([pc[j] for j in others])]),
                                    np.concatenate([ys[j] for j in others]))
        stack_preds.append(meta.predict(np.column_stack([pl[i], pc[i]])))
    meta = Ridge(alpha=1.0).fit(np.column_stack([np.concatenate(pl), np.concatenate(pc)]),
                                np.concatenate(ys))
    out["Stacked (Ridge on LightGBM, CatBoost)"] = (
        float(np.mean([mae(y, p) for y, p in zip(ys, stack_preds, strict=True)])),
        stack_preds, list(meta.coef_), float(meta.intercept_))
    return out


selection, chosen = [], {}
for mode, b in [("full", best), ("structured", best_struct)]:
    cands = candidates(b)
    for name, (cv, fold_preds, *_rest) in cands.items():
        # mean CV score + the score in each validation month (is a winner better every month?)
        selection.append({"mode": mode, "candidate": name, "cv_mae_lkr": round(cv, 1),
                          **{f"mae_{month}": round(mae(va["y"], p), 1)
                             for (month, _, va), p in zip(folds, fold_preds, strict=True)}})
    name = min(cands, key=lambda k: cands[k][0])
    cv, preds, weights, intercept = cands[name]
    # Calibrated ranges: absolute log errors on the MOST RECENT validation month (the fold
    # most like the final model). 50% / 80% of errors are smaller than these quantiles.
    res = np.abs(folds[-1][2]["y"].to_numpy() - preds[-1])
    chosen[mode] = {"name": name, "cv": cv, "weights": weights, "intercept": intercept,
                    "q50": float(np.quantile(res, 0.5)), "q80": float(np.quantile(res, 0.8))}
    print(f"\n[{mode}] selected on CV: {name} (CV MAE Rs {cv:,.0f})")
pd.DataFrame(selection).to_csv(REPORTS / "model_selection.csv", index=False)

# ---------------------------------------------------------------- 5. Refit on ALL training months
print("\nRefitting on all training months; scoring the test months once...")
train_f, (test_f, outl_f), text_model = add_text_score(train, [test, outliers])
y_tr = train_f["y"]
results, test_preds, t_all = [], {}, time.time()


def record(name, features, p_log, seconds, cv=None):
    test_preds[name] = p_log
    results.append({"model": name, "features": features, **rupee_metrics(test_f["y"], p_log),
                    "cv_mae_lkr": cv, "train_seconds": seconds})
    print(f"  {name:<44} MAE Rs {results[-1]['MAE_LKR']:>8,.0f}  R2 {results[-1]['R2']:.3f}")


def timed(f):
    t = time.time()
    out = f()
    return out, time.time() - t


# Baselines (same full feature set)
onehot = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                            ("num", StandardScaler(), NUM + [TEXT_SCORE])])
m, s = timed(lambda: Pipeline([("prep", onehot), ("m", LinearRegression())])
             .fit(for_catboost(train_f[FULL]), y_tr))
record("Linear Regression (baseline)", "full", m.predict(for_catboost(test_f[FULL])), s)
m, s = timed(lambda: Pipeline([("prep", tree_prep(FULL)),
                               ("m", DecisionTreeRegressor(max_depth=12, random_state=SEED))])
             .fit(for_catboost(train_f[FULL]), y_tr))
record("Decision Tree (baseline)", "full", m.predict(for_catboost(test_f[FULL])), s)
# Ensembles with default settings (shows what tuning adds)
m, s = timed(lambda: make_lightgbm({}, SEED).fit(for_lightgbm(train_f[FULL]), y_tr))
record("LightGBM (default)", "full", predict_member("lightgbm", m, test_f[FULL]), s)
m, s = timed(lambda: CatBoostRegressor(cat_features=CAT, random_seed=SEED, verbose=0,
                                       allow_writing_files=False).fit(for_catboost(train_f[FULL]), y_tr))
record("CatBoost (default)", "full", predict_member("catboost", m, test_f[FULL]), s)

# Tuned models; boosting uses the rounds found on the most recent fold
fitted = {}
for kind in ["random_forest", "lightgbm", "catboost"]:
    (m, _), s = timed(lambda k=kind: fit(k, best[k]["params"], train_f[FULL], y_tr,
                                         rounds=best[k]["rounds"][-1]))
    fitted[kind] = m
    record(f"{NAMES[kind]} (tuned)", "full", predict(kind, m, test_f[FULL]), s, best[kind]["cv"])

# The deployed models: one per serving mode
final = {}
for mode, features, b in [("full", FULL, best), ("structured", STRUCTURED, best_struct)]:
    c = chosen[mode]
    members = []
    for kind in ["lightgbm", "catboost"]:
        if mode == "full":
            members.append((kind, fitted[kind]))
        else:
            members.append((kind, fit(kind, b[kind]["params"], train_f[features], y_tr,
                                      rounds=b[kind]["rounds"][-1])[0]))
    keep = [i for i, w in enumerate(c["weights"]) if w != 0]          # single model: drop the other
    final[mode] = Ensemble(features, [members[i] for i in keep], [c["weights"][i] for i in keep],
                           c["intercept"], name=c["name"])
    label = "with ad description" if mode == "full" else "form only"
    record(f"v2 deployed, {label}: {c['name']}", mode, final[mode].predict_log(test_f), None, c["cv"])

# Previous champion (v1) on the same test ads, for the gate and the report
if (V1 / "catboost_model.cbm").exists():
    v1 = CatBoostRegressor()
    v1.load_model(str(V1 / "catboost_model.cbm"))
    v1_features = json.loads((V1 / "metadata.json").read_text())["features"]
    record("v1 champion: tuned CatBoost, no keywords/text", "v1",
           v1.predict(for_catboost(test_f[v1_features])), None)

table = pd.DataFrame(results)
table.round(3).to_csv(REPORTS / "metrics.csv", index=False)
print(f"(refit + test took {time.time() - t_all:.0f}s)")

# ---------------------------------------------------------------- 6. Significance (paired bootstrap)
# Resample the test ads with replacement; each time compare two models' MAE on the SAME ads.
rng = np.random.default_rng(SEED)
true = np.expm1(test_f["y"].to_numpy())
err = {k: np.abs(np.expm1(v) - true) for k, v in test_preds.items()}
idx = rng.integers(0, len(true), size=(N_BOOT, len(true)))
full_name = [k for k in test_preds if k.startswith("v2 deployed, with")][0]
struct_name = [k for k in test_preds if k.startswith("v2 deployed, form")][0]
pairs = [(full_name, k) for k in test_preds if k != full_name]
pairs += [(struct_name, k) for k in test_preds if "v1" in k or "baseline" in k]
sig = []
for a, b in pairs:
    diff = err[b][idx].mean(axis=1) - err[a][idx].mean(axis=1)     # > 0: model a is better
    sig.append({"model": a, "compared_with": b, "mae_gain_lkr": float(err[b].mean() - err[a].mean()),
                "ci95_low": float(np.percentile(diff, 2.5)), "ci95_high": float(np.percentile(diff, 97.5)),
                "share_not_better": float((diff <= 0).mean())})
pd.DataFrame(sig).round(3).to_csv(REPORTS / "significance.csv", index=False)

# ---------------------------------------------------------------- 7. Sensitivity + range coverage
sens = []
for mode in ["full", "structured"]:
    p_clean = final[mode].predict_log(test_f)
    both = pd.concat([test_f, outl_f], ignore_index=True)
    p_both = final[mode].predict_log(both)
    sens.append({"mode": mode, "test_ads": len(test_f), "MAE_LKR_filtered_test": mae(test_f["y"], p_clean),
                 "test_ads_incl_outliers": len(both), "MAE_LKR_incl_outliers": mae(both["y"], p_both),
                 "median_APE_%_filtered": rupee_metrics(test_f["y"], p_clean)["median_APE_%"],
                 "median_APE_%_incl_outliers": rupee_metrics(both["y"], p_both)["median_APE_%"]})
    res = np.abs(test_f["y"].to_numpy() - p_clean)
    chosen[mode]["test_coverage_50"] = float((res <= chosen[mode]["q50"]).mean())
    chosen[mode]["test_coverage_80"] = float((res <= chosen[mode]["q80"]).mean())
    print(f"[{mode}] ranges: 50% range covers {chosen[mode]['test_coverage_50']:.0%} of test ads, "
          f"80% range covers {chosen[mode]['test_coverage_80']:.0%}")
pd.DataFrame(sens).round(3).to_csv(REPORTS / "sensitivity.csv", index=False)

# ---------------------------------------------------------------- 8. Save the challenger
joblib.dump({"structured": final["structured"], "full": final["full"], "text_model": text_model},
            CHALLENGER / "model.joblib", compress=3)


def scores(name):
    row = table[table["model"] == name].iloc[0]
    return {k: float(row[k]) for k in ["MAE_LKR", "RMSE_LKR", "MAPE_%", "median_APE_%", "R2"]}


metadata = {
    "model_generation": "v2",
    "features_structured": STRUCTURED, "features_full": FULL, "cat_features": CAT,
    "options": {c: sorted(df[c].astype(str).unique().tolist()) for c in CAT},
    "locations_by_district": df.groupby("district")["location"].unique().apply(sorted).apply(list).to_dict(),
    "data_period": f"{df['posted'].min():%b %Y} - {df['posted'].max():%b %Y}",
    "n_rows": int(len(df)), "n_train": int(len(train)), "n_test": int(len(test)),
    "ccpi_factor_to_latest": float(df["rent_est_nov2026"].sum() / df["rent_const_feb2023"].sum()),
    "ccpi_latest_month": "November 2026",
    "modes": {mode: {"model": chosen[mode]["name"], "cv_mae_lkr": chosen[mode]["cv"],
                     "weights": chosen[mode]["weights"], "intercept": chosen[mode]["intercept"],
                     "range_log_q50": chosen[mode]["q50"], "range_log_q80": chosen[mode]["q80"],
                     "test_coverage_50": chosen[mode]["test_coverage_50"],
                     "test_coverage_80": chosen[mode]["test_coverage_80"],
                     "test_metrics": scores(full_name if mode == "full" else struct_name)}
              for mode in ["structured", "full"]},
    # The gate compares this (form-only mode: what every user gets) with the champion's.
    "test_metrics": scores(struct_name),
    "best_params": {NAMES[k]: v["params"] for k, v in best.items()},
    "cv_scheme": f"expanding window by month, validate on {', '.join(CV_MONTHS)}",
    "n_trials_per_model": N_TRIALS,
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(CHALLENGER / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
print(f"\nChallenger saved to {CHALLENGER}/  ->  now run:  python -m src.gate")

# ---------------------------------------------------------------- 9. Figures
plot = table.sort_values("MAE_LKR", ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#2a78d6" if n.startswith("v2 deployed") else "#9fb7d9" for n in plot["model"]]
ax.barh(plot["model"], plot["MAE_LKR"] / 1e3, color=colors)
for i, v in enumerate(plot["MAE_LKR"] / 1e3):
    ax.text(v + 0.3, i, f"{v:,.1f}k", va="center", fontsize=8)
ax.set_xlabel("Mean absolute error on test months (Rs thousand / month, lower is better)")
ax.set_title("Model comparison (test set used once)")
fig.tight_layout()
fig.savefig(FIGS / "model_comparison.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 5))
pred = np.expm1(test_preds[full_name])
ax.scatter(true / 1e3, pred / 1e3, s=6, alpha=0.35, color="#2a78d6")
lim = [1, max(true.max(), pred.max()) / 1e3]
ax.plot(lim, lim, "--", color="#52514e", linewidth=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Actual rent, Feb-2023 prices (Rs thousand, log scale)")
ax.set_ylabel("Predicted rent (Rs thousand, log scale)")
ax.set_title("v2 model with ad description: actual vs predicted")
fig.tight_layout()
fig.savefig(FIGS / "actual_vs_predicted.png", dpi=150)

shap = final["full"].shap_log(test_f)
imp = pd.Series(np.abs(shap).mean(axis=0), index=[LABELS.get(f, f) for f in FULL]).sort_values()
fig, ax = plt.subplots(figsize=(6, 6))
ax.barh(imp.index, imp.values, color="#2a78d6")
ax.set_xlabel("Mean |SHAP| on test ads (effect on log rent)")
ax.set_title("What drives the predicted rent (v2)")
fig.tight_layout()
fig.savefig(FIGS / "feature_importance.png", dpi=150)

print("\nSaved model, metadata, reports and figures.")
print(table[["model", "MAE_LKR", "R2", "MAPE_%", "median_APE_%"]].round(3).to_string(index=False))
