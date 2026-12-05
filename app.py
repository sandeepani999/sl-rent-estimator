"""
STEP 3 - THE APPLICATION: Sri Lanka Rent Estimator dashboard (Streamlit)
Run locally:  streamlit run app.py
Deployed on:  Streamlit Community Cloud (main file = app.py)

Three tabs:
  1. Estimate          the form -> rent, calibrated ranges, what drives the estimate
  2. How it works      a static flow diagram filled in with the values of YOUR last estimate
  3. Model comparison  test-set results from reports/*.csv, grouped by input type

Every prediction goes through the same RentPredictor (validation + model) as the REST API
in api/main.py, so the app and the API always agree. Every model name shown here is read
from the deployed model and its metadata, never typed in by hand.
"""
import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.features import KEYWORDS, LABELS
from src.predictor import LIMITS, RentPredictor

REPORTS = Path("reports")
TEAL, PURPLE, GREY, RED = "#0f766e", "#6d28d9", "#475569", "#b91c1c"   # diagram + chart colours
BLUE, LIGHT = "#2563eb", "#cbd5e1"

st.set_page_config(page_title="Sri Lanka Rent Estimator", page_icon="🏠", layout="wide")


@st.cache_resource          # load the model once, not on every click
def load_predictor():
    return RentPredictor("models")


@st.cache_data
def load_reports():
    metrics = pd.read_csv(REPORTS / "metrics.csv")
    significance = pd.read_csv(REPORTS / "significance.csv")
    selection = pd.read_csv(REPORTS / "model_selection.csv")
    return metrics, significance, selection


def plain_model_name(model) -> str:
    """Describe a deployed Ensemble in plain words, from its actual members."""
    names = ["LightGBM" if kind == "lightgbm" else "CatBoost" for kind, _ in model.members]
    if len(names) == 1:
        return f"{names[0]} alone"
    how = "stacked with Ridge" if model.name.startswith("Stacked") else "averaged"
    return f"{' + '.join(names)}, {how}"


def rs(x) -> str:
    return f"Rs {x:,.0f}"


predictor = load_predictor()
meta, opt = predictor.meta, predictor.options
modes = meta["modes"]
plain = {m: plain_model_name(predictor.models[m]) for m in ["structured", "full"]}

# ------------------------------------------------------------------ header
st.title("🏠 Sri Lanka Rent Estimator")
model_line = (f"**Model:** {plain['full']}" if plain["full"] == plain["structured"] else
              f"**Model:** {plain['structured']} (form only) · {plain['full']} (with description)")
st.markdown(f"Estimates the monthly asking rent of a house or apartment, learned from "
            f"{meta['n_rows']:,} ikman.lk rental ads ({meta['data_period']}).  \n{model_line}")

tab_estimate, tab_how, tab_compare = st.tabs(["🏠 Estimate", "🔄 How it works", "📊 Model comparison"])

# ================================================================== TAB 1: ESTIMATE
with tab_estimate:
    # The widgets allow a wider range than the model accepts on purpose: the data contract in
    # RentPredictor.validate does the checking, so a bad value is rejected with a clear reason
    # (and the "How it works" tab shows where the flow stopped).
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            ptype = st.radio("Property type", opt["property_type"], horizontal=True,
                             index=opt["property_type"].index("House"))
            district = st.selectbox("District", opt["district"],
                                    index=opt["district"].index("Colombo"))
            areas = predictor.locations_by_district.get(district, opt["location"])
            location = st.selectbox("Area", areas, help="Areas with fewer than 15 ads are "
                                    "grouped as '<district> - other'.")
        with c2:
            beds = st.number_input("Bedrooms", 0, 30, 3, help="Accepted: %d–%d" % LIMITS["bedrooms"])
            baths = st.number_input("Bathrooms", 0, 30, 2, help="Accepted: %d–%d" % LIMITS["bathrooms"])
            furnishing = st.selectbox("Furnishing", opt["furnishing"],
                                      index=opt["furnishing"].index("Not stated"),
                                      help="Most ads (76%) do not say.")
        with c3:
            size = st.number_input("Floor area (sqft)", 0, 100_000, 1500, step=50,
                                   help="Accepted: %d–%d sqft" % LIMITS["size_sqft"])
            land = st.number_input("Land size (perches, houses only)", 0.0, 2000.0, 8.0, step=0.5,
                                   help="Accepted: %d–%d perches. Ignored for apartments."
                                   % LIMITS["land_perches"])

        st.write("**Amenities**")
        a = st.columns(6)
        flags = {col: a[i].checkbox(label) for i, (col, label) in enumerate([
            ("has_ac", "Air conditioning"), ("has_parking", "Parking"), ("has_pool", "Swimming pool"),
            ("has_gym", "Gym"), ("has_hot_water", "Hot water"), ("has_garden", "Garden")])}
        with st.expander("More details (optional)"):
            k = st.columns(4)
            for i, kw in enumerate(KEYWORDS):
                flags[kw] = k[i % 4].checkbox(LABELS[kw].strip("'"), key=kw)
        description = st.text_area(
            "Paste the ad description for a sharper estimate (optional)",
            placeholder="e.g. Brand new luxury two-storey house with servant room, A/C, hot water ...",
            help="Used only to calculate this estimate; it is not stored.", max_chars=10_000)
        submitted = st.button("Estimate rent", type="primary", width="stretch")

    if submitted:
        raw = {"property_type": ptype, "district": district, "location": location,
               "furnishing": furnishing, "bedrooms": beds, "bathrooms": baths, "size_sqft": size,
               "land_perches": land, **flags, "description": description}
        st.session_state["raw"] = raw
        st.session_state["bd"] = predictor.breakdown(raw)   # every step, for tabs 1 and 2

    bd = st.session_state.get("bd")
    if bd is None:
        st.info("Fill in the form and press **Estimate rent**.")
    elif "stopped" in bd:
        st.error(f"Input not accepted: {bd['stopped']}  \nThe model was not run. "
                 "See the **How it works** tab.")
    else:
        res, mode = bd["result"], bd["mode"]
        m1, m2 = st.columns(2)
        m1.metric("Market rent, Feb 2023 prices", f"{rs(res['rent_feb2023'])} / month")
        m2.metric(f"CCPI-adjusted estimate, {res['ccpi_month']}",
                  f"{rs(res['rent_ccpi_adjusted_estimate'])} / month",
                  f"+{(meta['ccpi_factor_to_latest'] - 1) * 100:.1f}% general inflation",
                  delta_color="off")

        # Range bar: 80% range (light), 50% range (dark), estimate (black tick)
        lo50, hi50 = res["range_50_feb2023"]
        lo80, hi80 = res["range_80_feb2023"]
        bands = pd.DataFrame([{"range": "80% range", "lo": lo80, "hi": hi80},
                              {"range": "50% range", "lo": lo50, "hi": hi50}])
        x = alt.X("lo:Q", title="Monthly rent, Feb 2023 prices (Rs)", axis=alt.Axis(format=",.0f"))
        chart = (alt.Chart(bands).mark_bar(height=26).encode(
                     x=x, x2="hi:Q",
                     color=alt.Color("range:N", scale=alt.Scale(domain=["80% range", "50% range"],
                                                                range=["#bfdbfe", BLUE]),
                                     legend=alt.Legend(title=None, orient="top")),
                     tooltip=[alt.Tooltip("range:N"), alt.Tooltip("lo:Q", format=",.0f"),
                              alt.Tooltip("hi:Q", format=",.0f")])
                 + alt.Chart(pd.DataFrame({"lo": [res["rent_feb2023"]]}))
                     .mark_tick(color="black", thickness=3, size=40).encode(x="lo:Q"))
        st.write(f"**Likely range:** {rs(lo50)} – {rs(hi50)} (50% range) · "
                 f"{rs(lo80)} – {rs(hi80)} (80% range)")
        st.altair_chart(chart, width="stretch", height=90)
        st.caption(f"Ranges are calibrated on held-out months: on the test ads, the 50% range "
                   f"contained the real rent {modes[mode]['test_coverage_50']:.0%} of the time and "
                   f"the 80% range {modes[mode]['test_coverage_80']:.0%} of the time.")

        st.write(f"**Estimate made {res['mode']}** with {plain[mode]}.")
        if bd["detected"]:
            st.info("Found in the description: " + ", ".join(bd["detected"]))

        st.subheader("What drives this estimate")
        f = pd.DataFrame(res["top_factors"])
        f["direction"] = f["effect_pct"].map(lambda e: "raises the rent" if e > 0 else "lowers the rent")
        bars = alt.Chart(f).mark_bar().encode(
            x=alt.X("effect_pct:Q", title="Effect on this estimate vs an average ad (%)"),
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises the rent", "lowers the rent"],
                                                           range=["#16a34a", RED]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["feature", alt.Tooltip("effect_pct:Q", format="+.1f", title="effect %")])
        st.altair_chart(bars, width="stretch", height=48 * len(f) + 90)
        st.caption(
            "How this is computed: both models predict log(rent), so their SHAP values add up. "
            "The blend's SHAP value for each input = Ridge weight × LightGBM's SHAP + Ridge weight × "
            "CatBoost's SHAP. Everything the pasted description changed (its wording score and any "
            "flags found in it) is summed into one factor, **Ad description text**. A SHAP value s "
            "multiplies the rent by exp(s), so the bar shows (exp(s) − 1) × 100%. These explain what "
            "the **model** learned from ads, not what causes rents.")

        with st.expander("What do the two numbers mean?"):
            st.write(
                "The model learned from ads posted **Sep 2022 – Apr 2023**, a period of high inflation. "
                "Every rent was first converted to **February 2023 prices** with the official Colombo "
                "Consumer Price Index (CCPI), so ads from different months are comparable. The first "
                "number is the model's estimate in those prices.\n\n"
                f"The second number scales it by the change in the CCPI up to {res['ccpi_month']}. The "
                "CCPI measures **general** prices, not rents, so treat it as a rough guide. Both are "
                "**asking** rents (what ads ask for), which can differ from agreed rents.")

# ================================================================== TAB 2: HOW IT WORKS
BOX_CSS = """
<style>
.flow {display:grid; grid-template-columns:1fr 28px 1fr 28px 1fr; gap:10px 0; align-items:stretch;
       font-family:sans-serif;}
.box {border:2px solid; border-radius:10px; padding:10px 12px; min-height:118px;}
.box h4 {margin:0 0 6px 0; font-size:15px;}
.box p {margin:2px 0; font-size:14px; line-height:1.35;}
.arrow {display:flex; align-items:center; justify-content:center; font-size:22px; color:#64748b;}
.down {grid-column:1 / span 5; text-align:right; padding-right:16%; font-size:13px; color:#64748b;}
.legend {font-family:sans-serif; font-size:13px; color:#334155; margin-top:10px;}
.sw {display:inline-block; width:12px; height:12px; border-radius:3px; margin:0 4px 0 12px;
     vertical-align:middle;}
</style>
"""
STYLES = {   # border colour, background colour
    "data": (TEAL, "#ccfbf1"), "model": (PURPLE, "#ede9fe"), "result": (GREY, "#e2e8f0"),
    "stopped": (RED, "#fee2e2"), "off": ("#cbd5e1", "#f8fafc"),
}


def box(n, title, lines, kind):
    border, bg = STYLES[kind]
    color = "#94a3b8" if kind == "off" else "#0f172a"
    body = "".join(f"<p>{line}</p>" for line in lines)
    return (f'<div class="box" style="border-color:{border}; background:{bg}; color:{color}">'
            f"<h4>{n} · {title}</h4>{body}</div>")


def flow_boxes(bd, raw) -> list:
    """The six boxes, filled in with the values of the user's last estimate."""
    e = html.escape
    if bd is None:                                   # nothing estimated yet: describe the steps
        return [box(1, "Your inputs", ["Type, area, rooms, size"], "data"),
                box(2, "Checks", ["Is every value allowed?"], "data"),
                box(3, "Ad text", ["Keywords + text score, if you paste a description"], "data"),
                box(4, "Two models", ["LightGBM and CatBoost each predict the rent"], "model"),
                box(5, "Blend", ["Ridge combines the two predictions"], "model"),
                box(6, "Result", ["Rent, CCPI-adjusted rent, likely range"], "result")]
    area = e(str(raw["location"]))
    size = f"{float(raw['size_sqft']):,.0f} sqft"
    b1 = box(1, "Your inputs", [f"{e(raw['property_type'])} in {area}",
                                f"{raw['bedrooms']} bed · {raw['bathrooms']} bath · {size}"], "data")
    if "stopped" in bd:
        b2 = box(2, "Checks", ["<b>Stopped:</b> " + e(bd["stopped"]), "The flow ends here."], "stopped")
        off = [box(3, "Ad text", ["not reached"], "off"), box(4, "Two models", ["not reached"], "off"),
               box(5, "Blend", ["not reached"], "off"), box(6, "Result", ["not reached"], "off")]
        return [b1, b2, *off]
    row, res = bd["row"], bd["result"]
    checks = ["Passed ✓ every value is in the allowed range"]
    if row["location"] != raw["location"]:
        checks.append(f"Area grouped as {e(row['location'])}")
    if raw["property_type"] == "Apartment":
        checks.append("Land set to 0 (apartment)")
    b2 = box(2, "Checks", checks, "data")
    if bd["mode"] == "full":
        found = ", ".join(e(d) for d in bd["detected"]) or "no extra keywords"
        b3 = box(3, "Ad text", [f"Found: {found}",
                                f"Text score: wording alone suggests ≈ {rs(bd['text_score_rent'])}"], "data")
    else:
        b3 = box(3, "Ad text", ["Skipped: no description pasted"], "off")
    b4 = box(4, "Two models" if len(bd["members"]) > 1 else "Model",
             [f"{m['model']}: {rs(m['rent'])}" for m in bd["members"]], "model")
    if len(bd["members"]) > 1:
        weights = " + ".join(f"{m['weight']:.2f} × {m['model']}" for m in bd["members"])
        b5 = box(5, "Blend", [f"Ridge weights (log scale): {weights} {bd['intercept']:+.2f}",
                              f"Blended: <b>{rs(res['rent_feb2023'])}</b>"], "model")
    else:
        b5 = box(5, "Blend", ["Single model: nothing to blend"], "off")
    lo80, hi80 = res["range_80_feb2023"]
    b6 = box(6, "Result", [f"Feb 2023: <b>{rs(res['rent_feb2023'])}</b>",
                           f"CCPI-adjusted ({e(res['ccpi_month'])}): "
                           f"{rs(res['rent_ccpi_adjusted_estimate'])}",
                           f"80% range: {rs(lo80)} – {rs(hi80)}"], "result")
    return [b1, b2, b3, b4, b5, b6]


with tab_how:
    bd, raw = st.session_state.get("bd"), st.session_state.get("raw")
    st.write("What happens when you press **Estimate rent**" +
             (" (showing your last estimate):" if bd else
              ". Make an estimate in the first tab and this diagram fills in with your values."))
    b = flow_boxes(bd, raw)
    arrow = '<div class="arrow">→</div>'
    st.html(BOX_CSS + '<div class="flow">' + b[0] + arrow + b[1] + arrow + b[2]
            + '<div class="down">↓ continues on the next row ↓</div>'
            + b[3] + arrow + b[4] + arrow + b[5] + "</div>"
            + f'<div class="legend"><span class="sw" style="background:{TEAL}"></span>data steps'
              f'<span class="sw" style="background:{PURPLE}"></span>model steps'
              f'<span class="sw" style="background:{GREY}"></span>result'
              f'<span class="sw" style="background:{RED}"></span>stopped'
              f'<span class="sw" style="background:#cbd5e1"></span>skipped</div>')
    st.caption("The app and the REST API run exactly this code (src/predictor.py). Both models "
               "predict log(rent); Ridge combines the logs, and the result is converted back to rupees.")

# ================================================================== TAB 3: MODEL COMPARISON
SHORT = {   # long names in reports/metrics.csv -> short chart labels
    "Linear Regression (baseline)": "Linear Regression", "Decision Tree (baseline)": "Decision Tree",
}


def chart_label(name: str) -> str:
    if name.startswith("v2 deployed"):
        return "★ Deployed model (v2)"
    if name.startswith("v1"):
        return "Previous model (v1)"
    return SHORT.get(name, name)


with tab_compare:
    metrics, significance, selection = load_reports()
    st.write(f"Every number below was measured **once** on **{meta['n_test']:,} ads from Feb–Apr 2023** "
             f"that the models never saw (trained on {meta['n_train']:,} earlier ads). Models are "
             "compared **only with models that had the same inputs**.")

    m = metrics.copy()
    m["inputs"] = m["features"].map({"full": "With ad description", "structured": "Form only",
                                     "v1": "Form only"})
    m["label"] = m["model"].map(chart_label)
    m["role"] = m["model"].map(lambda n: "deployed" if n.startswith("v2") else
                               "previous" if n.startswith("v1") else "other")

    measure = st.radio("Measure", ["Average error (MAE, Rs)", "Typical % error (median)", "R² (0–1)"],
                       horizontal=True)
    col, fmt, better = {"Average error (MAE, Rs)": ("MAE_LKR", ",.0f", "shorter is better"),
                        "Typical % error (median)": ("median_APE_%", ".1f", "shorter is better"),
                        "R² (0–1)": ("R2", ".3f", "longer is better")}[measure]

    st.subheader("1 · Accuracy, grouped by input type")
    left, right = st.columns([3, 2])
    for container, group in [(left, "With ad description"), (right, "Form only")]:
        g = m[m["inputs"] == group].sort_values(col, ascending=(col != "R2"))
        c = alt.Chart(g).mark_bar().encode(
            x=alt.X(f"{col}:Q", title=f"{measure} – {better}"),
            y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("role:N", scale=alt.Scale(domain=["deployed", "previous", "other"],
                                                      range=[BLUE, GREY, LIGHT]), legend=None),
            tooltip=["model", alt.Tooltip(f"{col}:Q", format=fmt)])
        text = c.mark_text(align="left", dx=4).encode(text=alt.Text(f"{col}:Q", format=fmt),
                                                      color=alt.value("#0f172a"))
        container.markdown(f"**{group}**")
        container.altair_chart((c + text), width="stretch", height=max(34 * len(g) + 50, 160))
    full_m = m[m["model"].str.startswith("v2 deployed, with")].iloc[0]
    st.caption(f"Blue = deployed model, grey = the previous model (v1). The baselines and single models "
               f"were trained with the description inputs, so they appear only in that group. On average "
               f"the deployed model is off by {rs(full_m['MAE_LKR'])} a month with a description; for a "
               f"typical ad the error is about {full_m['median_APE_%']:.0f}%.")

    # ---- 2. does the text help?
    st.subheader("2 · Does pasting the ad description help?")
    form_m = m[m["model"].str.startswith("v2 deployed, form")].iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric("Form only (MAE)", rs(form_m["MAE_LKR"]))
    k2.metric("With description (MAE)", rs(full_m["MAE_LKR"]),
              f"{full_m['MAE_LKR'] - form_m['MAE_LKR']:,.0f} Rs", delta_color="inverse")
    txt = significance[significance["model"].str.startswith("v2 deployed, with")
                       & significance["compared_with"].str.startswith("v2 deployed, form")]
    if len(txt):
        r = txt.iloc[0]
        verdict = "a real gain ✔" if r["ci95_low"] > 0 else "not a clear gain"
        k3.metric("95% interval of the gain", f"Rs {r['ci95_low']:,.0f} – {r['ci95_high']:,.0f}", verdict,
                  delta_color="normal" if r["ci95_low"] > 0 else "off")

    # ---- 3. which differences are real? (like with like only)
    st.subheader("3 · Which differences are real?")
    s = significance.copy()
    s["group"] = s["model"].map(lambda n: "With ad description" if "with ad description" in n
                                else "Form only")
    s["other_inputs"] = s["compared_with"].map(
        lambda n: m.set_index("model").loc[n, "inputs"] if n in set(m["model"]) else None)
    s = s[s["group"] == s["other_inputs"]].copy()           # like with like
    prefix = s["group"].map({"With ad description": "", "Form only": "Form only: "})
    s["vs"] = prefix + "vs " + s["compared_with"].map(chart_label)
    s["verdict"] = s.apply(lambda r: "deployed model better" if r["ci95_low"] > 0 else
                           "deployed model worse" if r["ci95_high"] < 0 else "no clear difference", axis=1)
    base = alt.Chart(s).encode(y=alt.Y("vs:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)))
    color = alt.Color("verdict:N", scale=alt.Scale(
        domain=["deployed model better", "no clear difference", "deployed model worse"],
        range=["#16a34a", "#94a3b8", RED]), legend=alt.Legend(title=None, orient="top"))
    ci = (base.mark_rule(strokeWidth=3).encode(x=alt.X("ci95_low:Q", title="Rs saved per ad by the "
                                                       "deployed model (95% interval)"),
                                               x2="ci95_high:Q", color=color)
          + base.mark_point(filled=True, size=80).encode(
              x="mae_gain_lkr:Q", color=color,
              tooltip=["compared_with", alt.Tooltip("mae_gain_lkr:Q", format=",.0f", title="gain Rs"),
                       alt.Tooltip("ci95_low:Q", format=",.0f"), alt.Tooltip("ci95_high:Q", format=",.0f")])
          + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q"))
    st.altair_chart(ci, width="stretch", height=34 * len(s) + 40)
    st.caption("Paired bootstrap: the test ads were resampled 2,000 times and the error difference "
               "recomputed each time. If the line crosses the dashed zero line, the difference could "
               "be luck.")

    # ---- 4. why a blend and not a single model? (filled in from the reports, see below)
    st.subheader("4 · Why a blend and not one model?")
    by_month = [c for c in selection.columns if c.startswith("mae_")]
    sel = selection.copy()
    sel["mode"] = sel["mode"].map({"full": "With ad description", "structured": "Form only"})
    show = sel.rename(columns={"candidate": "Candidate", "cv_mae_lkr": "Validation MAE (mean)",
                               **{c: f"MAE {c[4:]}" for c in by_month}})
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%,.0f")
                                for c in show.columns if "MAE" in c})
    cat = significance[significance["model"].str.startswith("v2 deployed, with")
                       & (significance["compared_with"] == "CatBoost (tuned)")]
    if len(cat):
        r = cat.iloc[0]
        if r["ci95_low"] <= 0 <= r["ci95_high"]:
            st.warning(f"**Honest result:** on the test months the deployed blend is **not** "
                       f"significantly better than tuned CatBoost alone (difference {rs(r['mae_gain_lkr'])}, "
                       f"95% interval {rs(r['ci95_low'])} to {rs(r['ci95_high'])}).")
    # The reason for the deployed choice, written from the validation numbers (not by hand)
    reasons = []
    for key, label in [("structured", "Form only"), ("full", "With ad description")]:
        rows = selection[selection["mode"] == key].set_index("candidate")
        chosen = modes[key]["model"]
        singles = rows.loc[[c for c in ["LightGBM", "CatBoost"] if c in rows.index]]
        best_single = singles["cv_mae_lkr"].idxmin()
        line = (f"- **{label}:** {plain[key]} had a validation MAE of {rs(rows.loc[chosen, 'cv_mae_lkr'])}; "
                f"the best single model ({best_single}) had {rs(rows.loc[best_single, 'cv_mae_lkr'])}")
        if by_month and chosen != best_single:
            gaps = [rows.loc[best_single, c] - rows.loc[chosen, c] for c in by_month]
            wins = sum(g > 0 for g in gaps)
            line += (f", and the blend was better in **{wins} of {len(by_month)}** validation months "
                     f"(by {rs(min(gaps))} to {rs(max(gaps))} a month)")
        reasons.append(line + ".")
    st.markdown("**Why it is kept:** the deployed setup was fixed *before* the test months were "
                "opened, by the lowest month-by-month validation error (table above), so it was "
                "not chosen by looking at the test results.\n" + "\n".join(reasons))

    # ---- 5. can you trust the ranges?
    st.subheader("5 · Can you trust the ranges?")
    cov = pd.DataFrame([{"range": f"{'Form only' if k == 'structured' else 'With description'} · {p}% range",
                         "promised": p / 100, "achieved": modes[k][f"test_coverage_{p}"]}
                        for k in ["structured", "full"] for p in (50, 80)])
    cov_chart = (alt.Chart(cov).mark_bar(color=BLUE).encode(
                     x=alt.X("achieved:Q", title="Share of test ads whose real rent fell inside the range",
                             axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                     y=alt.Y("range:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                     tooltip=["range", alt.Tooltip("achieved:Q", format=".1%")])
                 + alt.Chart(cov).mark_tick(color="black", thickness=3, size=30).encode(
                     x="promised:Q", y=alt.Y("range:N", sort=None)))
    st.altair_chart(cov_chart, width="stretch", height=180)
    st.caption("Black tick = what the range promises; blue bar = what actually happened on the test ads. "
               "Bar ending at the tick = honest ranges.")

    with st.expander("How were the models tested?"):
        st.markdown(
            "- **Time split:** trained on ads posted before 1 Feb 2023, tested on ads from Feb–Apr 2023, "
            "like using the model on future ads.\n"
            "- **Tuning and selection** used only the training months, validating month by month "
            "(train Sep–Oct → check Nov; Sep–Nov → Dec; Sep–Dec → Jan).\n"
            "- **Same budget:** Random Forest, LightGBM and CatBoost each tried "
            f"{meta['n_trials_per_model']} random settings on the same folds.\n"
            "- **Test used once**, after every choice had been made.\n"
            "- **Quality gate:** a new model replaces the old one only if it is more accurate "
            "(see reports/gate_log.csv).")

# ------------------------------------------------------------------ footer
st.divider()
with st.expander("Model details"):
    st.markdown(
        f"- **Model version:** `{predictor.version}` (first 12 characters of the SHA-256 of "
        "models/model.joblib; the same value as the API's /version and reports/gate_log.csv)\n"
        f"- **Form only:** {plain['structured']} · **With description:** {plain['full']}\n"
        f"- **Trained:** {meta['trained_at']} on {meta['n_train']:,} ads; tested on {meta['n_test']:,} ads\n"
        f"- **Prices:** Feb 2023 rupees; CCPI-adjusted to {meta['ccpi_latest_month']} "
        f"(× {meta['ccpi_factor_to_latest']:.4f})")
st.caption(
    "Based on advertised (asking) rents from ikman.lk, Sep 2022 – Apr 2023 "
    "(Sri Lanka Property Ads Dataset, O. Mudannayake, Kaggle, ODC-By). Asking rents can differ from "
    "agreed rents. The CCPI-adjusted figure applies the official Colombo Consumer Price Index (DCS) and is "
    "an indicative estimate: general prices are not the same as rents. Not a valuation.")
