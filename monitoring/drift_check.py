"""
MONITORING: data drift (Evidently) + model quality over time.

Compares the inputs the model sees now ("current") with the inputs it was trained on
("reference" = training months). If many features have drifted, retraining is recommended.

Run:
  python -m monitoring.drift_check                       current = test months (Feb-Apr 2023)
  python -m monitoring.drift_check --current simulated   a deliberately drifted dataset,
                                                         to show the detector works
  python -m monitoring.drift_check --current logs/replay_normal.jsonl
                                                         inputs sent to the live API by replay.py
Out:
  reports/drift_report_<name>.html   full Evidently report (open in a browser)
  reports/drift_summary_<name>.json  short summary + retrain recommendation
"""
import argparse
import ast
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA = Path("data/processed/rentals_clean.csv")
REPORTS = Path("reports")
CAT = ["property_type", "district", "location", "furnishing"]
NUM = ["bedrooms", "bathrooms", "size_sqft", "land_perches"]
AMEN = ["has_ac", "has_parking", "has_pool", "has_gym", "has_hot_water", "has_garden"]
RETRAIN_SHARE = 0.3        # retrain if 30% or more of the monitored features have drifted


def load_data():
    return pd.read_csv(DATA)


def simulated_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """A plausible market shift: more apartment ads in central Colombo, bigger and more often
    furnished homes. Used only to demonstrate that drift detection works."""
    rng = np.random.default_rng(seed)
    cur = df[df["split"] == "test"].copy()
    central = [loc for loc in ["Colombo 2", "Colombo 3", "Colombo 5", "Colombo 7", "Rajagiriya"]
               if loc in set(df["location"])]
    flip = rng.random(len(cur)) < 0.5
    cur.loc[flip, "property_type"] = "Apartment"
    cur.loc[flip, "land_perches"] = 0
    cur.loc[flip, "district"] = "Colombo"
    cur.loc[flip, "location"] = rng.choice(central, flip.sum())
    cur["size_sqft"] = (cur["size_sqft"] * 1.4).clip(150, 20_000).round()
    cur.loc[rng.random(len(cur)) < 0.5, "furnishing"] = "Furnished"
    cur.loc[rng.random(len(cur)) < 0.4, "has_ac"] = 1
    return cur


def load_current(spec: str, df: pd.DataFrame):
    if spec == "test":
        return "test_months", df[df["split"] == "test"]
    if spec == "simulated":
        return "simulated", simulated_drift(df)
    path = Path(spec)
    rows = [json.loads(line)["input"] for line in path.read_text().splitlines() if line.strip()]
    return path.stem, pd.DataFrame(rows)


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, name: str) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    cols = CAT + NUM + AMEN
    ref, cur = ref[cols].copy(), cur[cols].copy()
    for c in CAT:
        ref[c], cur[c] = ref[c].astype(str), cur[c].astype(str)
    definition = DataDefinition(categorical_columns=CAT + AMEN, numerical_columns=NUM)
    report = Report([DataDriftPreset()])
    result = report.run(Dataset.from_pandas(cur, data_definition=definition),
                        Dataset.from_pandas(ref, data_definition=definition))
    REPORTS.mkdir(exist_ok=True)
    result.save_html(str(REPORTS / f"drift_report_{name}.html"))

    drifted, scores, evidently_count = [], {}, None
    for m in result.dict()["metrics"]:
        cfg = m["config"] if isinstance(m["config"], dict) else ast.literal_eval(m["config"])
        if cfg["type"].endswith("DriftedColumnsCount"):
            evidently_count = m["value"]                                # Evidently's own summary
        elif cfg["type"].endswith("ValueDrift"):
            col, method, threshold = cfg["column"], cfg["method"], float(cfg["threshold"])
            score = float(m["value"])
            scores[col] = {"method": method, "score": round(score, 4), "threshold": threshold}
            # statistical tests return a p-value (drift if p < threshold);
            # distance measures return a distance (drift if distance >= threshold)
            pvalue_tests = ["p_value", "chi-square", "k-s", "z-test", "fisher"]
            is_pvalue = any(t in method.lower() for t in pvalue_tests)
            if (score < threshold) if is_pvalue else (score >= threshold):
                drifted.append(col)
    share = len(drifted) / len(cols)
    return {"current": name, "rows_reference": len(ref), "rows_current": len(cur),
            "features_monitored": len(cols), "features_drifted": drifted,
            "share_drifted": round(share, 3), "retrain_recommended": share >= RETRAIN_SHARE,
            "evidently_summary": evidently_count, "scores": scores}


def quality_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Model quality on labelled test months (possible because the true rents are known)."""
    from src.predictor import RentPredictor
    p = RentPredictor()
    test = df[df["split"] == "test"].copy()
    test["pred"] = [r["rent_feb2023"] for r in p.predict(test[p.features].to_dict("records"))]
    test["abs_err"] = (test["pred"] - test["rent_const_feb2023"]).abs()
    test["ape"] = test["abs_err"] / test["rent_const_feb2023"] * 100
    return (test.groupby("posted_month")
                .agg(ads=("ape", "size"), MAE_LKR=("abs_err", "mean"), median_APE_pct=("ape", "median"))
                .round(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", default="test",
                    help="'test', 'simulated', or a JSONL log written by monitoring/replay.py")
    args = ap.parse_args()

    df = load_data()
    name, cur = load_current(args.current, df)
    summary = drift_report(df[df["split"] == "train"], cur, name)
    (REPORTS / f"drift_summary_{name}.json").write_text(json.dumps(summary, indent=2))

    print(f"Reference: {summary['rows_reference']:,} training ads | "
          f"Current ({name}): {summary['rows_current']:,}")
    print(f"Drifted features: {len(summary['features_drifted'])}/{summary['features_monitored']} "
          f"({summary['share_drifted']:.0%}) {summary['features_drifted']}")
    print("RETRAIN RECOMMENDED" if summary["retrain_recommended"] else "No retraining needed")
    print(f"Report: reports/drift_report_{name}.html")

    if args.current == "test":
        q = quality_by_month(df)
        q.to_csv(REPORTS / "quality_by_month.csv")
        print("\nModel quality on the test months (true rents known):")
        print(q.to_string())


if __name__ == "__main__":
    main()
