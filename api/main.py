"""
REST API for the Sri Lanka Rent Estimator (FastAPI + Pydantic).

Run locally:   uvicorn api.main:app --reload            -> http://127.0.0.1:8000/docs
In Docker:     see Dockerfile (deployed on Render)

Endpoints
  GET  /health              is the service up and the model loaded?
  GET  /version             model version, training period, test metrics
  POST /predict             one property -> estimated rent (+ explanation)
  POST /predict/batch       up to 1,000 properties; invalid rows are rejected, not guessed
  GET  /monitoring/summary  counts and input statistics since the service started

Two layers of input validation (the "data contract"):
  1. Pydantic: types, ranges and NO unknown fields (extra="forbid"). A request that sends
     e.g. the rent itself as an input is rejected, which guards against target leakage.
  2. RentPredictor.validate: categories must exist in the training data.
"""
import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.predictor import InvalidInput, RentPredictor

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rent-api")

predictor = RentPredictor("models")
STARTED = datetime.now(timezone.utc)
STATS = {"requests": 0, "predictions": 0, "rejected": 0, "latency_ms_total": 0.0,
         "rent_sum": 0.0, "by_type": Counter(), "by_district": Counter(), "by_mode": Counter()}

app = FastAPI(
    title="Sri Lanka Rent Estimator API",
    version=predictor.version,
    description="Estimates monthly rent for houses and apartments in Sri Lanka. "
                "LightGBM + CatBoost models trained on ikman.lk rental ads (Sep 2022 - Apr 2023), "
                "CCPI-adjusted. Send the ad description for a sharper estimate. "
                "Asking-price estimates, not valuations.",
)


@app.exception_handler(RequestValidationError)
async def count_rejected(request: Request, exc: RequestValidationError):
    """Requests that fail Pydantic validation never reach the endpoint; count them too."""
    STATS["requests"] += 1
    STATS["rejected"] += 1
    return await request_validation_exception_handler(request, exc)


def _reason(e: Exception) -> str:
    if isinstance(e, ValidationError):
        err = e.errors()[0]
        field = ".".join(str(x) for x in err["loc"])
        return f"{field}: {err['msg']}"
    return str(e)[:200]


class RentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")      # unknown fields -> 422 (leakage guard)

    property_type: Literal["House", "Apartment"]
    district: str = Field(examples=["Colombo"])
    location: str = Field(examples=["Dehiwala"])
    furnishing: Literal["Furnished", "Semi-furnished", "Unfurnished", "Not stated"] = "Not stated"
    bedrooms: int = Field(ge=1, le=10, examples=[3])
    bathrooms: int = Field(ge=1, le=10, examples=[2])
    size_sqft: float = Field(ge=150, le=20_000, examples=[1500])
    land_perches: float = Field(default=0, ge=0, le=400, examples=[8],
                                description="Houses: 1-400 perches. Ignored for apartments.")
    has_ac: bool = False
    has_parking: bool = False
    has_pool: bool = False
    has_gym: bool = False
    has_hot_water: bool = False
    has_garden: bool = False
    # Model v2 keyword flags (what the ad says about quality, layout or use)
    kw_luxury: bool = False
    kw_sea_view: bool = False
    kw_brand_new: bool = False
    kw_upstairs: bool = False
    kw_ground_floor: bool = False
    kw_servant_room: bool = False
    kw_office_use: bool = False
    kw_two_storey: bool = False
    kw_annex: bool = False
    kw_security: bool = False
    kw_lift: bool = False
    description: str | None = Field(
        default=None, max_length=10_000,
        description="Optional: the ad's title/description. Enables the more accurate text model "
                    "and switches on amenities/keywords it mentions.")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[dict] = Field(max_length=1000)


def _record(row: dict, result: dict, latency_ms: float):
    STATS["predictions"] += 1
    STATS["latency_ms_total"] += latency_ms
    STATS["rent_sum"] += result["rent_feb2023"]
    STATS["by_type"][row["property_type"]] += 1
    STATS["by_district"][row["district"]] += 1
    STATS["by_mode"][result["mode"]] += 1
    row = {k: v for k, v in row.items() if k != "description"}   # do not log users' free text
    # One JSON line per prediction: inputs, output, model version, latency.
    # Render keeps these in its log stream; they are the raw material for drift monitoring.
    log.info(json.dumps({"event": "prediction", "time": datetime.now(timezone.utc).isoformat(),
                         "model_version": predictor.version, "latency_ms": round(latency_ms, 1),
                         "input": row, "rent_feb2023": result["rent_feb2023"]}))


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True, "model_version": predictor.version}


@app.get("/version")
def version():
    m = predictor.meta
    return {"model_version": predictor.version, "generation": m.get("model_generation"),
            "trained_on": m.get("data_period"), "training_rows": m.get("n_rows"),
            "modes": {k: {"model": v["model"], "test_metrics": v["test_metrics"],
                          "range_coverage_on_test": {"50%": v["test_coverage_50"],
                                                     "80%": v["test_coverage_80"]}}
                      for k, v in m["modes"].items()},
            "best_params": m.get("best_params"), "ccpi_latest_month": m.get("ccpi_latest_month")}


@app.post("/predict")
def predict(req: RentRequest, explain: bool = True):
    STATS["requests"] += 1
    t0 = time.perf_counter()
    try:
        row = predictor.validate(req.model_dump())
    except InvalidInput as e:
        STATS["rejected"] += 1
        raise HTTPException(status_code=422, detail=str(e)) from None
    result = predictor.predict([row], explain=explain)[0]
    _record(row, result, (time.perf_counter() - t0) * 1000)
    return result


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    STATS["requests"] += 1
    valid, rejected = [], []
    for i, item in enumerate(req.items):
        try:
            valid.append((i, predictor.validate(RentRequest(**item).model_dump())))
        except (ValidationError, InvalidInput) as e:  # Pydantic or contract violation
            rejected.append({"index": i, "reason": _reason(e)})
    STATS["rejected"] += len(rejected)
    t0 = time.perf_counter()
    results = predictor.predict([r for _, r in valid]) if valid else []
    per_row_ms = (time.perf_counter() - t0) * 1000 / max(len(valid), 1)
    for (_, row), res in zip(valid, results, strict=True):
        _record(row, res, per_row_ms)
    return {"accepted": len(valid), "rejected": len(rejected), "rejections": rejected,
            "predictions": [{"index": i, **res} for (i, _), res in zip(valid, results, strict=True)]}


@app.get("/monitoring/summary")
def monitoring_summary():
    n = STATS["predictions"]
    return {"since": STARTED.isoformat(), "model_version": predictor.version,
            "requests": STATS["requests"], "predictions": n, "rejected_inputs": STATS["rejected"],
            "avg_latency_ms": round(STATS["latency_ms_total"] / n, 1) if n else None,
            "avg_predicted_rent_feb2023": round(STATS["rent_sum"] / n, 0) if n else None,
            "by_property_type": dict(STATS["by_type"]), "by_mode": dict(STATS["by_mode"]),
            "top_districts": dict(STATS["by_district"].most_common(5))}
