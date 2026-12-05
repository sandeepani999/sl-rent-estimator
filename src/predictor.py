"""
Shared prediction logic, used by BOTH the Streamlit app (app.py) and the API (api/main.py),
so every input is validated and every prediction is made in exactly the same way.

Two serving modes (model v2):
  form only         the user fills in the form          -> "structured" model
  with description  the user also pastes the ad text    -> "full" model: the text adds a
                    text score (TF-IDF + Ridge) and switches on any amenity/keyword flags
                    found in it, using the SAME rules as training (src/features.py)

The "data contract" (LIMITS + allowed categories) mirrors the cleaning rules in
src/prepare_data.py: the model only ever receives inputs that look like its training data.
"""
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import FLAGS, LABELS, TEXT_SCORE, ad_text, furnishing, text_flags
from src.models import predict_member

# Same domain rules as prepare_data.py step 5
LIMITS = {
    "bedrooms": (1, 10),
    "bathrooms": (1, 10),
    "size_sqft": (150, 20_000),
    "land_perches": (1, 400),          # houses only; apartments always 0
}
MAX_DESCRIPTION = 10_000               # characters
MODE_NAMES = {"structured": "form only", "full": "with ad description"}
DESCRIPTION_FACTOR = "Ad description text"   # one explanation factor for everything the text added
MIN_SQFT_PER_BEDROOM = 150             # below this, a warning (not a rejection)
# Words that name the property type in a description (used only for a note, never to override)
TYPE_WORDS = {"House": r"\b(?:house|bungalow|villa)\b", "Apartment": r"\b(?:apartments?|flats?|condo\w*)\b"}


class InvalidInput(ValueError):
    """Raised when an input breaks the data contract."""


class RentPredictor:
    def __init__(self, model_dir="models"):
        model_dir = Path(model_dir)
        model_path = model_dir / "model.joblib"
        bundle = joblib.load(model_path)
        self.models = {"structured": bundle["structured"], "full": bundle["full"]}
        self.text_model = bundle["text_model"]
        self.meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.features = self.meta["features_structured"]
        self.options = self.meta["options"]
        self.locations_by_district = self.meta["locations_by_district"]
        # Model version = first 12 characters of the model file's SHA-256 hash.
        # Any retrained model gets a new version automatically.
        self.version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

    # ------------------------------------------------------------------ data contract
    def validate(self, raw: dict) -> dict:
        """Check one input against the data contract and return a clean row.
        Raises InvalidInput with a readable message if anything is wrong."""
        row = dict(raw)
        for col in ["property_type", "furnishing"]:
            if row.get(col) not in self.options[col]:
                raise InvalidInput(f"{col}: {row.get(col)!r} is not one of {self.options[col]}")
        if row.get("district") not in self.options["district"]:
            raise InvalidInput(f"district: {row.get('district')!r} is not a district in the training data")

        district = row["district"]
        known = self.locations_by_district.get(district, [])
        if row.get("location") not in known:
            other = f"{district} - other"
            if other in self.options["location"]:
                row["location"] = other            # same rule as rare locations in training
            elif known:
                raise InvalidInput(f"location: {row.get('location')!r} is not a known area in {district}")
            else:
                raise InvalidInput(f"district: no training data for {district!r}")

        for col in ["bedrooms", "bathrooms", "size_sqft"]:
            lo, hi = LIMITS[col]
            try:
                val = float(row.get(col))
            except (TypeError, ValueError):
                raise InvalidInput(f"{col} must be a number") from None
            if not lo <= val <= hi:
                raise InvalidInput(f"{col}: {val:g} is outside the allowed range {lo}-{hi}")
            row[col] = val

        if row["property_type"] == "Apartment":
            row["land_perches"] = 0.0               # land does not apply to apartments
        else:
            lo, hi = LIMITS["land_perches"]
            try:
                land = float(row.get("land_perches"))
            except (TypeError, ValueError):
                raise InvalidInput("land_perches must be a number for houses") from None
            if not lo <= land <= hi:
                raise InvalidInput(f"land_perches: a house needs a land size of {lo}-{hi} perches "
                                   f"(got {land:g}). Choose Apartment if there is no land.")
            row["land_perches"] = land

        for col in FLAGS:                           # amenities + keywords: missing means "no"
            row[col] = int(bool(row.get(col, 0)))

        desc = row.get("description")
        if desc is not None and not isinstance(desc, str):
            raise InvalidInput("description must be text")
        desc = (desc or "").strip()
        if len(desc) > MAX_DESCRIPTION:
            raise InvalidInput(f"description is longer than {MAX_DESCRIPTION:,} characters")
        clean = {f: row[f] for f in self.features}
        clean["description"] = desc or None
        return clean

    # ------------------------------------------------------------------ warnings
    @staticmethod
    def warnings(row: dict) -> list[str]:
        """Odd but possible inputs: the estimate is still made, with a short note.
        (Impossible inputs are rejected by validate instead.)"""
        out = []
        if row["size_sqft"] / row["bedrooms"] < MIN_SQFT_PER_BEDROOM:
            out.append(f"Small for {row['bedrooms']:g} bedrooms: {row['size_sqft'] / row['bedrooms']:,.0f} "
                       f"sqft per bedroom (under {MIN_SQFT_PER_BEDROOM}). Check the floor area.")
        if row["bathrooms"] > row["bedrooms"] + 2:
            out.append(f"{row['bathrooms']:g} bathrooms for {row['bedrooms']:g} bedrooms is unusual. "
                       "Check both numbers.")
        if row.get("description"):
            text = row["description"].lower()
            other = "Apartment" if row["property_type"] == "House" else "House"
            if re.search(TYPE_WORDS[other], text) and not re.search(TYPE_WORDS[row["property_type"]], text):
                sounds = "an apartment" if other == "Apartment" else "a house"
                out.append(f"The description sounds like {sounds}, but the form says "
                           f"{row['property_type']}. The form value was used.")
        return out

    # ------------------------------------------------------------------ prediction
    def _with_text(self, row: dict) -> tuple[dict, list, list]:
        """Full mode: add flags and furnishing found in the description (same rules as
        training). Returns the updated row, the labels of what was detected, and the
        columns that the description changed (used to group the explanation)."""
        row = dict(row)
        text = ad_text("", row["description"])
        detected, changed = [], [TEXT_SCORE]
        for col, val in text_flags(text).items():
            if val and not row[col]:
                row[col] = 1
                detected.append(LABELS[col])
                changed.append(col)
        if row["furnishing"] == "Not stated" and furnishing(text) != "Not stated":
            row["furnishing"] = furnishing(text)
            detected.append(f"Furnishing: {row['furnishing']}")
            changed.append("furnishing")
        return row, detected, changed

    def _frame(self, rows: list[dict], mode: str):
        """Model input table for rows of one mode (+ the text score in full mode)."""
        prepared = [self._with_text(r) if mode == "full" else (r, [], []) for r in rows]
        X = pd.DataFrame([r for r, _, _ in prepared])
        if mode == "full":
            X[TEXT_SCORE] = self.text_model.score([ad_text("", r["description"]) for r in rows])
        return X, prepared

    def predict(self, rows: list[dict], explain: bool = False) -> list[dict]:
        """rows must already be validated. Returns one result dict per row, in order."""
        out = [None] * len(rows)
        for mode in ["structured", "full"]:
            idx = [i for i, r in enumerate(rows) if (r.get("description") is not None) == (mode == "full")]
            if not idx:
                continue
            X, prepared = self._frame([rows[i] for i in idx], mode)
            model, info = self.models[mode], self.meta["modes"][mode]
            log_rent = model.predict_log(X)
            shap = model.shap_log(X) if explain else None
            for j, i in enumerate(idx):
                _, detected, changed = prepared[j]
                out[i] = self._result(mode, info, log_rent[j], detected,
                                      None if shap is None else shap[j], model.features, changed,
                                      rows[i]["property_type"])
                out[i]["warnings"] = self.warnings(rows[i])
        return out

    def _result(self, mode, info, log_rent, detected, shap, features, changed=(),
                property_type="House") -> dict:
        def band(q):            # calibrated range: log prediction +/- the error quantile
            return [round(float(np.expm1(log_rent - q)), 0), round(float(np.expm1(log_rent + q)), 0)]

        rent = float(np.expm1(log_rent))
        res = {
            "rent_feb2023": round(rent, 0),
            "range_50_feb2023": band(info["range_log_q50"]),
            "range_80_feb2023": band(info["range_log_q80"]),
            "rent_ccpi_adjusted_estimate": round(rent * self.meta["ccpi_factor_to_latest"], 0),
            "ccpi_month": self.meta["ccpi_latest_month"],
            "mode": MODE_NAMES[mode],
            "model": info["model"],
            "model_version": self.version,
        }
        if mode == "full":
            res["detected_in_description"] = detected
        if shap is not None:
            # shap = the blend's SHAP values in log space (Ensemble.shap_log: each model's SHAP
            # x its Ridge weight, summed). Everything the pasted description changed (text score
            # + flags/furnishing found in it) is summed into ONE factor; SHAP values are additive.
            # For an apartment, land is always 0: that is part of being an apartment, so its
            # SHAP value is added to "Property type" (a "Land size" factor would be misleading).
            factors = {}
            for f, s in zip(features, shap, strict=True):
                name = DESCRIPTION_FACTOR if f in changed else LABELS.get(f, f)
                if f == "land_perches" and property_type == "Apartment":
                    name = LABELS["property_type"]
                factors[name] = factors.get(name, 0.0) + float(s)
            # The model predicts log(rent), so a SHAP value s multiplies the rent by exp(s):
            # effect in % = (exp(s) - 1) x 100, relative to the average training ad.
            top = sorted(factors.items(), key=lambda t: -abs(t[1]))[:6]
            res["top_factors"] = [{"feature": f, "effect_pct": round(float(np.expm1(s) * 100), 1)}
                                  for f, s in top]
        return res

    def predict_one(self, raw: dict, explain: bool = True) -> dict:
        return self.predict([self.validate(raw)], explain=explain)[0]

    def breakdown(self, raw: dict) -> dict:
        """Every step of one estimate, for the app's 'How it works' diagram.
        Same code path as predict(); it also returns what each model predicted on its own."""
        try:
            row = self.validate(raw)
        except InvalidInput as e:
            return {"stopped": str(e)}
        mode = "full" if row["description"] else "structured"
        X, prepared = self._frame([row], mode)
        model = self.models[mode]
        members = [{"model": "LightGBM" if kind == "lightgbm" else "CatBoost", "weight": w,
                    "rent": float(np.expm1(predict_member(kind, m, X[model.features])[0]))}
                   for (kind, m), w in zip(model.members, model.weights, strict=True)]
        return {"row": row, "mode": mode, "detected": prepared[0][1],
                "text_score_rent": float(np.expm1(X[TEXT_SCORE][0])) if mode == "full" else None,
                "members": members, "intercept": model.intercept,
                "result": self.predict([row], explain=True)[0]}
