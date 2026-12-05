"""
Shared prediction logic, used by BOTH the Streamlit app (app.py) and the API (api/main.py),
so every input is validated and every prediction is made in exactly the same way.

The "data contract" (LIMITS + allowed categories) mirrors the cleaning rules in
src/prepare_data.py: the model only ever receives inputs that look like its training data.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

# Same domain rules as prepare_data.py step 5
LIMITS = {
    "bedrooms": (1, 10),
    "bathrooms": (1, 10),
    "size_sqft": (150, 20_000),
    "land_perches": (1, 400),          # houses only; apartments always 0
}
AMENITIES = ["has_ac", "has_parking", "has_pool", "has_gym", "has_hot_water", "has_garden"]
LABELS = {
    "property_type": "Property type", "district": "District", "location": "Area",
    "furnishing": "Furnishing", "bedrooms": "Bedrooms", "bathrooms": "Bathrooms",
    "size_sqft": "Floor area", "land_perches": "Land size", "has_ac": "Air conditioning",
    "has_parking": "Parking", "has_pool": "Swimming pool", "has_gym": "Gym",
    "has_hot_water": "Hot water", "has_garden": "Garden",
}


class InvalidInput(ValueError):
    """Raised when an input breaks the data contract."""


class RentPredictor:
    def __init__(self, model_dir="models"):
        model_dir = Path(model_dir)
        model_path = model_dir / "catboost_model.cbm"
        self.model = CatBoostRegressor()
        self.model.load_model(str(model_path))
        self.meta = json.loads((model_dir / "metadata.json").read_text())
        self.features = self.meta["features"]
        self.cat_features = self.meta["cat_features"]
        self.options = self.meta["options"]
        self.locations_by_district = self.meta["locations_by_district"]
        # Model version = first 12 characters of the model file's SHA-256 hash.
        # Any retrained model gets a new version automatically.
        self.version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

    # ------------------------------------------------------------------ data contract
    def validate(self, raw: dict) -> dict:
        """Check one input against the data contract and return a clean feature row.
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
                raise InvalidInput(f"land_perches: {land:g} is outside the allowed range {lo}-{hi}")
            row["land_perches"] = land

        for col in AMENITIES:
            row[col] = int(bool(row.get(col, 0)))
        return {f: row[f] for f in self.features}

    # ------------------------------------------------------------------ prediction
    def predict(self, rows: list[dict], explain: bool = False) -> list[dict]:
        """rows must already be validated. Returns one result dict per row."""
        X = pd.DataFrame(rows)[self.features]
        rent_base = np.expm1(self.model.predict(X))              # Feb-2023 prices
        err = self.meta["test_median_ape_pct"] / 100
        factor = self.meta["ccpi_factor_to_latest"]
        out = [{
            "rent_feb2023": round(float(r), 0),
            "range_feb2023": [round(float(r * (1 - err)), 0), round(float(r * (1 + err)), 0)],
            "rent_ccpi_adjusted_estimate": round(float(r * factor), 0),
            "ccpi_month": self.meta["ccpi_latest_month"],
            "model_version": self.version,
        } for r in rent_base]

        if explain:
            shap = self.model.get_feature_importance(
                Pool(X, cat_features=self.cat_features), type="ShapValues")[:, :-1]
            for res, s in zip(out, shap, strict=True):
                pct = (np.exp(s) - 1) * 100
                eff = sorted(zip(self.features, pct, strict=True), key=lambda t: -abs(t[1]))[:6]
                res["top_factors"] = [{"feature": LABELS.get(f, f), "effect_pct": round(float(e), 1)}
                                      for f, e in eff]
        return out

    def predict_one(self, raw: dict, explain: bool = True) -> dict:
        return self.predict([self.validate(raw)], explain=explain)[0]
