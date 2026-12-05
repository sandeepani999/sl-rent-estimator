"""
STEP 3 - THE APPLICATION: Sri Lanka Rent Estimator (Streamlit)
Run locally:  streamlit run app.py
Deployed on:  Streamlit Community Cloud (main file = app.py)

Uses the same RentPredictor (validation + prediction) as the REST API in api/main.py,
so the app and the API always agree.
"""
import pandas as pd
import streamlit as st

from src.predictor import InvalidInput, RentPredictor

st.set_page_config(page_title="Sri Lanka Rent Estimator", page_icon="🏠")


@st.cache_resource          # load the model once, not on every click
def load():
    return RentPredictor("models")


predictor = load()
meta, opt = predictor.meta, predictor.options

st.title("🏠 Sri Lanka Rent Estimator")
st.caption(f"Estimates the monthly rent of a house or apartment, learned from "
           f"{meta['n_rows']:,} ikman.lk rental ads ({meta['data_period']}) "
           f"with a tuned CatBoost model · model version `{predictor.version}`")

# ------------------------------------------------------------------ inputs
c1, c2 = st.columns(2)
with c1:
    ptype = st.radio("Property type", opt["property_type"], horizontal=True,
                     index=opt["property_type"].index("House"))
    district = st.selectbox("District", opt["district"],
                            index=opt["district"].index("Colombo") if "Colombo" in opt["district"] else 0)
    location = st.selectbox("Area", predictor.locations_by_district.get(district, opt["location"]))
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
    try:
        res = predictor.predict_one({
            "property_type": ptype, "district": district, "location": location,
            "furnishing": furnishing, "bedrooms": beds, "bathrooms": baths,
            "size_sqft": size, "land_perches": land, **amen,
        })
    except InvalidInput as e:
        st.error(f"Input not accepted: {e}")
        st.stop()

    factor = meta["ccpi_factor_to_latest"]
    m1, m2 = st.columns(2)
    m1.metric("Market rent, early 2023", f"Rs {res['rent_feb2023']:,.0f} / month")
    m2.metric(f"CCPI-adjusted estimate, {res['ccpi_month']}",
              f"Rs {res['rent_ccpi_adjusted_estimate']:,.0f} / month",
              f"+{(factor - 1) * 100:.1f}% general inflation", delta_color="off")
    lo, hi = res["range_feb2023"]
    err = meta["test_median_ape_pct"] / 100
    st.write(f"Likely range (early 2023): **Rs {lo:,.0f} – Rs {hi:,.0f}**. "
             f"Half of the test ads were within ±{err:.0%} of the model's estimate.")

    st.subheader("What drives this estimate")
    for f in res["top_factors"]:
        st.write(f"{'⬆️' if f['effect_pct'] > 0 else '⬇️'} **{f['feature']}** "
                 f"{f['effect_pct']:+.1f}% compared with an average ad")

    with st.expander("Model details"):
        tm = meta.get("test_metrics") or {}
        st.write(pd.DataFrame([{
            "Model version": predictor.version,
            "Trained on": meta["data_period"],
            "Test MAE (Rs)": f"{tm['MAE_LKR']:,.0f}" if tm else "-",
            "Test R²": f"{tm['R2']:.3f}" if tm else "-",
        }]).T.rename(columns={0: ""}))

st.divider()
st.caption(
    "Based on advertised (asking) rents from ikman.lk, Sep 2022 – Apr 2023 "
    "(Sri Lanka Property Ads Dataset, O. Mudannayake, Kaggle, ODC-By). "
    "The current figure applies the official Colombo Consumer Price Index (DCS) and is an "
    "indicative estimate: general prices are not the same as rents. Not a valuation."
)
