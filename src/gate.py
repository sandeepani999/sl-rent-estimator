"""
QUALITY GATE: champion vs challenger (as in the MLOps workshop).

  champion   = the model in production          models/catboost_model.cbm + metadata.json
  challenger = a newly trained model             models/challenger/...

The challenger replaces the champion ONLY if it is better on the same held-out test set
(lower MAE in rupees, without making R² worse by more than a small tolerance).
Every decision is written to reports/gate_log.csv, so model changes are traceable.

Run:
  python -m src.gate                  compare and promote if the challenger wins
  python -m src.gate --dry-run        compare only
  python -m src.gate --init-champion  first time only: record the test metrics of the model
                                      already in models/ (read from reports/metrics.csv)
"""
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

MODELS = Path("models")
CHALLENGER = MODELS / "challenger"
GATE_LOG = Path("reports/gate_log.csv")
R2_TOLERANCE = 0.005          # challenger may not lose more than this much R²


def _version(model_dir: Path) -> str:
    return hashlib.sha256((model_dir / "catboost_model.cbm").read_bytes()).hexdigest()[:12]


def _metrics(model_dir: Path):
    meta_path = model_dir / "metadata.json"
    if not (model_dir / "catboost_model.cbm").exists() or not meta_path.exists():
        return None
    return json.loads(meta_path.read_text()).get("test_metrics")


def decide(champion: dict | None, challenger: dict) -> tuple[bool, str]:
    """Return (promote?, reason). Pure function, so it is easy to unit-test."""
    if champion is None:
        return True, "no champion yet: challenger becomes champion"
    better_mae = challenger["MAE_LKR"] < champion["MAE_LKR"]
    r2_ok = challenger["R2"] >= champion["R2"] - R2_TOLERANCE
    if better_mae and r2_ok:
        return True, (f"MAE improved Rs {champion['MAE_LKR']:,.0f} -> Rs {challenger['MAE_LKR']:,.0f}, "
                      f"R2 {champion['R2']:.3f} -> {challenger['R2']:.3f}")
    if not better_mae:
        return False, (f"MAE not better (champion Rs {champion['MAE_LKR']:,.0f}, "
                       f"challenger Rs {challenger['MAE_LKR']:,.0f})")
    return False, f"R2 dropped too much ({champion['R2']:.3f} -> {challenger['R2']:.3f})"


def _log(decision: str, reason: str, champ_v, chall_v):
    GATE_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not GATE_LOG.exists()
    with GATE_LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "decision", "champion_version", "challenger_version", "reason"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    decision, champ_v, chall_v, reason])


def init_champion():
    """Backfill test metrics for the model already in models/ (trained before the gate existed)."""
    meta_path = MODELS / "metadata.json"
    meta = json.loads(meta_path.read_text())
    with open("reports/metrics.csv") as f:
        row = next(r for r in csv.DictReader(f) if r["model"] == "CatBoost (tuned)")
    meta["test_metrics"] = {k: float(row[k]) for k in ["MAE_LKR", "RMSE_LKR", "MAPE_%", "R2"]}
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    _log("INIT", "registered existing model as champion", _version(MODELS), "-")
    print(f"Champion {_version(MODELS)} registered with metrics {meta['test_metrics']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--init-champion", action="store_true")
    args = ap.parse_args()
    if args.init_champion:
        return init_champion()

    chall = _metrics(CHALLENGER)
    if chall is None:
        raise SystemExit("No challenger found. Run  python src/train.py  first.")
    champ = _metrics(MODELS)
    champ_v = _version(MODELS) if champ else "-"
    chall_v = _version(CHALLENGER)

    print(f"{'':<12}{'Champion':>14}{'Challenger':>14}")
    for k in ["MAE_LKR", "RMSE_LKR", "MAPE_%", "R2"]:
        c = f"{champ[k]:,.3f}" if champ else "-"
        print(f"{k:<12}{c:>14}{chall[k]:>14,.3f}")

    promote, reason = decide(champ, chall)
    print(("PROMOTE: " if promote else "KEEP CHAMPION: ") + reason)
    if args.dry_run:
        return
    if promote:
        for name in ["catboost_model.cbm", "metadata.json"]:
            shutil.copy2(CHALLENGER / name, MODELS / name)
        print(f"Champion is now {chall_v}. Commit models/ to deploy it.")
    _log("PROMOTE" if promote else "REJECT", reason, champ_v, chall_v)


if __name__ == "__main__":
    main()
