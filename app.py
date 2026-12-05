"""
STEP 3 - THE APPLICATION: Sri Lanka Rent Estimator (Streamlit)
Run locally:  streamlit run app.py
Deployed on:  Streamlit Community Cloud (main file = app.py)

Uses the same RentPredictor (validation + prediction) as the REST API in api/main.py,
so the app and the API always agree.
"""
import pandas as pd
import streamlit as st

from src.features import KEYWORDS, LABELS
from src.predictor import InvalidInput, RentPredictor

st.set_page_config(page_title="Sri Lanka Rent Estimator", page_icon="🏠")


@st.cache_resource          # load the model once, not on every click
def load():
    return RentPredictor("models")


predictor = load()
meta, opt = predictor.meta, predictor.options
modes = meta["modes"]

st.title("🏠 Sri Lanka Rent Estimator")
st.caption(f"Estimates the monthly asking rent of a house or apartment, learned from "
           f"{meta['n_rows']:,} ikman.lk rental ads ({meta['data_period']}) "
           f"· model version `{predictor.version}`")

# ------------------------------------------------------------------ inputs
c1, c2 = st.columns(2)
with c1:
    ptype = st.radio("Property type", opt["property_type"], horizontal=True,
                     index=opt["property_type"].index("House"))
    district = st.selectbox("District", opt["district"],
                            index=opt["district"].index("Colombo") if "Colombo" in opt["district"] else 0)
    location = st.selectbox("Area", predictor.locations_by_district.get(district, opt["location"]),
                            help="Areas with fewer than 15 ads are grouped as '<district> - other'.")
    furnishing = st.selectbox("Furnishing", opt["furnishing"],   # default: not stated, as in most ads
                              index=opt["furnishing"].index("Not stated"))
with c2:
    beds = st.number_input("Bedrooms", 1, 10, 3)
    baths = st.number_input("Bathrooms", 1, 10, 2)
    size = st.number_input("Floor area (sqft)", 150, 20000, 1500, step=50)
    land = (st.number_input("Land size (perches)", 1.0, 400.0, 8.0, step=0.5)
            if ptype == "House" else 0.0)

st.write("**Amenities**")
a1, a2, a3 = st.columns(3)
flags = {
    "has_ac": a1.checkbox("Air conditioning"),
    "has_parking": a1.checkbox("Parking"),
    "has_pool": a2.checkbox("Swimming pool"),
    "has_gym": a2.checkbox("Gym"),
    "has_hot_water": a3.checkbox("Hot water"),
    "has_garden": a3.checkbox("Garden"),
}
with st.expander("More details (optional)"):
    cols = st.columns(3)
    for i, kw in enumerate(KEYWORDS):
        flags[kw] = cols[i % 3].checkbox(LABELS[kw].strip("'"), key=kw)

description = st.text_area(
    "Paste the ad description for a sharper estimate (optional)",
    placeholder="e.g. Brand new luxury two-storey house with servant room, A/C, hot water ...",
    help="The text is used only to calculate this estimate. It is not stored.",
    max_chars=10_000)

# ------------------------------------------------------------------ estimate
if st.button("Estimate rent", type="primary", use_container_width=True):
    try:
        res = predictor.predict_one({
            "property_type": ptype, "district": district, "location": location,
            "furnishing": furnishing, "bedrooms": beds, "bathrooms": baths,
            "size_sqft": size, "land_perches": land, **flags, "description": description,
        })
    except InvalidInput as e:
        st.error(f"Input not accepted: {e}")
        st.stop()

    mode = "full" if res["mode"] == "with ad description" else "structured"
    factor = meta["ccpi_factor_to_latest"]
    m1, m2 = st.columns(2)
    m1.metric("Market rent, Feb 2023 prices", f"Rs {res['rent_feb2023']:,.0f} / month")
    m2.metric(f"CCPI-adjusted estimate, {res['ccpi_month']}",
              f"Rs {res['rent_ccpi_adjusted_estimate']:,.0f} / month",
              f"+{(factor - 1) * 100:.1f}% general inflation", delta_color="off")

    lo50, hi50 = res["range_50_feb2023"]
    lo80, hi80 = res["range_80_feb2023"]
    st.write(f"**Likely range (Feb 2023 prices):** Rs {lo50:,.0f} – {hi50:,.0f} (50% range) · "
             f"Rs {lo80:,.0f} – {hi80:,.0f} (80% range)")
    st.caption(f"Ranges are calibrated on held-out months: on the test ads, the 50% range "
               f"contained the real rent {modes[mode]['test_coverage_50']:.0%} of the time and the "
               f"80% range {modes[mode]['test_coverage_80']:.0%} of the time. "
               f"Estimate made {res['mode']}.")
    if res.get("detected_in_description"):
        st.info("Found in the description: " + ", ".join(res["detected_in_description"]))

    with st.expander("What do the two numbers mean?"):
        st.write(
            "The model learned from ads posted **Sep 2022 – Apr 2023**, a period of high inflation. "
            "Every rent was first converted to **February 2023 prices** with the official Colombo "
            "Consumer Price Index (CCPI), so ads from different months are comparable. The first "
            "number is the model's estimate in those prices.\n\n"
            f"The second number scales it by the change in the CCPI up to {res['ccpi_month']}. The "
            "CCPI measures **general** prices, not rents, so treat it as a rough guide.")

    st.subheader("What drives this estimate")
    for f in res["top_factors"]:
        st.write(f"{'⬆️' if f['effect_pct'] > 0 else '⬇️'} **{f['feature']}** "
                 f"{f['effect_pct']:+.1f}% compared with an average ad")
    st.caption("SHAP values: how much each input moved this estimate up or down compared with an "
               "average training ad. They explain what the **model** learned from ads, not "
               "what causes rents.")

with st.expander("How accurate is the model?"):
    rows = []
    for key, label in [("structured", "Form only"), ("full", "With ad description")]:
        tm = modes[key]["test_metrics"]
        rows.append({"Mode": label, "Model": modes[key]["model"],
                     "Typical error (median)": f"±{tm['median_APE_%']:.0f}%",
                     "Mean abs. error": f"Rs {tm['MAE_LKR']:,.0f}", "R²": f"{tm['R2']:.3f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Scored once on {meta['n_test']:,} ads from Feb – Apr 2023 that the model never saw "
               f"(trained on {meta['n_train']:,} earlier ads). Settings were chosen by month-by-month "
               "cross-validation inside the training period.")

st.divider()
st.caption(
    "Based on advertised (asking) rents from ikman.lk, Sep 2022 – Apr 2023 "
    "(Sri Lanka Property Ads Dataset, O. Mudannayake, Kaggle, ODC-By). Asking rents can differ from "
    "agreed rents. The current figure applies the official Colombo Consumer Price Index (DCS) and is an "
    "indicative estimate: general prices are not the same as rents. Not a valuation."
)
