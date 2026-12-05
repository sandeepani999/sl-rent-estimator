"""
REPLAY: act as users and send requests to the deployed API (as in the MLOps workshop).

  python -m monitoring.replay --url https://YOUR-API.onrender.com --mode normal --rows 300
  python -m monitoring.replay --url ... --mode bugs   --rows 100   # 30% broken inputs
  python -m monitoring.replay --url ... --mode drift  --rows 300   # shifted market

Every input that was sent is saved to logs/replay_<mode>.jsonl, so you can then run
  python -m monitoring.drift_check --current logs/replay_<mode>.jsonl
Uses only the Python standard library for HTTP, so it runs anywhere.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from monitoring.drift_check import AMEN, CAT, NUM, load_data, simulated_drift

FIELDS = CAT + NUM + AMEN


def _post(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def make_rows(mode: str, n: int, seed: int = 1) -> list[dict]:
    df = load_data()
    source = simulated_drift(df) if mode == "drift" else df[df["split"] == "test"]
    sample = source.sample(n=min(n, len(source)), random_state=seed)[FIELDS]
    rows = []
    for r in sample.to_dict("records"):
        r = {k: (bool(v) if k in AMEN else v) for k, v in r.items()}
        r["bedrooms"], r["bathrooms"] = int(r["bedrooms"]), int(r["bathrooms"])
        rows.append(r)
    if mode == "bugs":                       # break 30% of the rows in typical ways
        rng = np.random.default_rng(seed)
        for i in rng.choice(len(rows), int(0.3 * len(rows)), replace=False):
            kind = i % 4
            if kind == 0:
                rows[i]["bedrooms"] = 0                          # impossible value
            elif kind == 1:
                rows[i]["size_sqft"] = 999_999                   # typo with extra digits
            elif kind == 2:
                rows[i]["district"] = "Atlantis"                 # unknown category
            else:
                rows[i]["rent_lkr"] = 75_000                     # leaked target as an input
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="API base URL, e.g. https://xxx.onrender.com")
    ap.add_argument("--mode", choices=["normal", "bugs", "drift"], default="normal")
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args()
    base = args.url.rstrip("/")

    print("Waking the API (a free Render service can take ~1 minute after sleeping)...")
    print("  health:", _get(f"{base}/health", timeout=180))

    rows = make_rows(args.mode, args.rows)
    accepted = rejected = 0
    reasons = []
    t0 = time.time()
    for i in range(0, len(rows), args.batch):
        res = _post(f"{base}/predict/batch", {"items": rows[i:i + args.batch]})
        accepted += res["accepted"]
        rejected += res["rejected"]
        reasons += [r["reason"] for r in res["rejections"]]
    elapsed = time.time() - t0

    Path("logs").mkdir(exist_ok=True)
    out = Path(f"logs/replay_{args.mode}.jsonl")
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps({"input": r}, default=float) + "\n")

    print(f"Sent {len(rows)} rows in {elapsed:.1f}s -> accepted {accepted}, rejected {rejected}")
    for reason, count in pd.Series(reasons).str.split(":").str[0].value_counts().items():
        print(f"  rejected because of {reason}: {count}")
    print("API monitoring summary:", _get(f"{base}/monitoring/summary"))
    print(f"Inputs saved to {out}  ->  python -m monitoring.drift_check --current {out}")


if __name__ == "__main__":
    main()
