"""
STEP 3 - THE APPLICATION: Sri Lanka Rent Estimator
Run locally:  streamlit run app.py
Deploy:       Streamlit Community Cloud, main file = app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor, Pool

st.set_page_config(page_title="Sri Lanka Rent Estimator", page_icon="🏠")


@st.cache_resource          # load the model once, not on every click
def load():
    model = CatBoostRegressor()
    model.load_model("models/catboost_model.cbm")
    meta = json.loads(Path("models/metadata.json").read_text())
    return model, meta


model, meta = load()
opt = meta["options"]
rng = meta["num_ranges"]          # [min, median, max] for each numeric feature

st.title("🏠 Sri Lanka Rent Estimator")
st.caption(f"Estimates the monthly rent of a house or apartment, learned from "
           f"{meta['n_rows']:,} ikman.lk rental ads ({meta['data_period']}) "
           f"with a tuned CatBoost model.")

# ------------------------------------------------------------------ inputs
c1, c2 = st.columns(2)
with c1:
    ptype = st.radio("Property type", opt["property_type"], horizontal=True,
                     index=opt["property_type"].index("House"))
    district = st.selectbox("District", opt["district"],
                            index=opt["district"].index("Colombo") if "Colombo" in opt["district"] else 0)
    location = st.selectbox("Area", meta["locations_by_district"].get(district, opt["location"]))
    furnishing = st.selectbox("Furnishing", opt["furnishing"])
with c2:
    beds = st.number_input("Bedrooms", 1, 10, 3)
    baths = st.number_input("Bathrooms", 1, 10, 2)
    size = st.number_input("Floor area (sqft)", 150, 20000, 1500, step=50)
    land = (st.number_input("Land size (perches)", 1.0, 400.0, 8.0, step=0.5)
            if ptype == "House" else 0.0)

st.write("**Amenities mentioned**")
a1, a2, a3 = st.columns(3)
amen = {
    "has_ac": a1.checkbox("Air conditioning"),
    "has_parking": a1.checkbox("Parking"),
    "has_pool": a2.checkbox("Swimming pool"),
    "has_gym": a2.checkbox("Gym"),
    "has_hot_water": a3.checkbox("Hot water"),
    "has_garden": a3.checkbox("Garden"),
}

if st.button("Estimate rent", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "property_type": ptype, "district": district, "location": location,
        "furnishing": furnishing, "bedrooms": beds, "bathrooms": baths,
        "size_sqft": size, "land_perches": land,
        **{k: int(v) for k, v in amen.items()},
    }])[meta["features"]]

    rent_2023 = float(np.expm1(model.predict(row)[0]))          # Feb-2023 prices
    rent_now = rent_2023 * meta["ccpi_factor_to_latest"]       # CCPI-adjusted
    err = meta["test_median_ape_pct"] / 100                    # typical error on test ads

    m1, m2 = st.columns(2)
    m1.metric("Market rent, early 2023", f"Rs {rent_2023:,.0f} / month")
    m2.metric(f"CCPI-adjusted estimate, {meta['ccpi_latest_month']}",
              f"Rs {rent_now:,.0f} / month",
              f"+{(meta['ccpi_factor_to_latest'] - 1) * 100:.1f}% general inflation",
              delta_color="off")
    st.write(f"Likely range (early 2023): **Rs {rent_2023 * (1 - err):,.0f} – "
             f"Rs {rent_2023 * (1 + err):,.0f}**. Half of the test ads were within "
             f"±{err:.0%} of the model's estimate.")

    # ---- explain THIS estimate with SHAP values (built into CatBoost)
    shap = model.get_feature_importance(
        Pool(row, cat_features=meta["cat_features"]), type="ShapValues")[0][:-1]
    labels = {"property_type": "Property type", "district": "District", "location": "Area",
              "furnishing": "Furnishing", "bedrooms": "Bedrooms", "bathrooms": "Bathrooms",
              "size_sqft": "Floor area", "land_perches": "Land size", "has_ac": "Air conditioning",
              "has_parking": "Parking", "has_pool": "Swimming pool", "has_gym": "Gym",
              "has_hot_water": "Hot water", "has_garden": "Garden"}
    eff = pd.DataFrame({"feature": [labels.get(f, f) for f in meta["features"]],
                        "effect": (np.exp(shap) - 1) * 100})
    eff = eff.reindex(eff["effect"].abs().sort_values(ascending=False).index).head(6)
    st.subheader("What drives this estimate")
    for _, r in eff.iterrows():
        st.write(f"{'⬆️' if r['effect'] > 0 else '⬇️'} **{r['feature']}** "
                 f"{r['effect']:+.1f}% compared with an average ad")

st.divider()
st.caption(
    "Based on advertised (asking) rents from ikman.lk, Sep 2022 – Apr 2023 "
    "(Sri Lanka Property Ads Dataset, O. Mudannayake, Kaggle, ODC-By). "
    "The current figure applies the official Colombo Consumer Price Index (DCS) and is an "
    "indicative estimate: general prices are not the same as rents. Not a valuation."
)
