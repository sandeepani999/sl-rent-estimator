"""
QUALITY GATE: champion vs challenger (as in the MLOps workshop).

  champion   = the model in production          models/model.joblib + metadata.json
  challenger = a newly trained model             models/challenger/...
  (v1 champions were a single models/catboost_model.cbm: still recognised)

The challenger replaces the champion ONLY if it is better on the same held-out test set
(lower MAE in rupees, without making R² worse by more than a small tolerance).
Every decision is written to reports/gate_log.csv, so model changes are traceable.

Run:
  python -m src.gate                  compare and promote if the challenger wins
  python -m src.gate --dry-run        compare only
  python -m src.gate --init-champion  first time only: record the test metrics of the model
                                      already in models/ (read from reports/metrics.csv)
  python -m src.gate --override "REASON"
                                      promote even if the challenger scores lower, e.g. when the
                                      champion's scores are known to be wrong (inflated by a leak).
                                      The reason and both scores are written to the gate log.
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


MODEL_FILES = ["model.joblib", "catboost_model.cbm"]     # v2 format first, then v1


def _model_file(model_dir: Path):
    return next((model_dir / f for f in MODEL_FILES if (model_dir / f).exists()), None)


def _version(model_dir: Path) -> str:
    return hashlib.sha256(_model_file(model_dir).read_bytes()).hexdigest()[:12]


def _metrics(model_dir: Path):
    meta_path = model_dir / "metadata.json"
    if _model_file(model_dir) is None or not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8")).get("test_metrics")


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


def apply_override(promote: bool, reason: str, override: str | None) -> tuple[bool, str, str]:
    """Return (promote?, reason, decision label). An override must give a reason; it is logged
    together with the normal comparison, so the log shows that the gate was overruled and why."""
    if override is None:
        return promote, reason, "PROMOTE" if promote else "REJECT"
    if not override.strip():
        raise SystemExit("--override needs a reason, e.g. --override \"leakage fix: ...\"")
    return True, f"OVERRIDE: {override.strip()} | gate said: {reason}", "PROMOTE (override)"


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
    ap.add_argument("--override", metavar="REASON",
                    help="promote even if the gate would reject; the reason is logged")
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

    promote, reason, decision = apply_override(*decide(champ, chall), args.override)
    print(("PROMOTE: " if promote else "KEEP CHAMPION: ") + reason)
    if args.dry_run:
        return
    if promote:
        new_file = _model_file(CHALLENGER)
        for f in MODEL_FILES:                     # remove the old champion's model file
            if f != new_file.name and (MODELS / f).exists():
                (MODELS / f).unlink()
        for path in [new_file, CHALLENGER / "metadata.json"]:
            shutil.copy2(path, MODELS / path.name)
        print(f"Champion is now {chall_v}. Commit models/ to deploy it.")
    _log(decision, reason, champ_v, chall_v)


if __name__ == "__main__":
    main()
