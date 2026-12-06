"""
STEP 3 - THE APPLICATION: Sri Lanka Rent Estimator dashboard (Streamlit)
Run locally:  streamlit run app.py
Deployed on:  Streamlit Community Cloud (main file = app.py)

Four pages (sidebar navigation):
  1. Property details      the form
  2. How it's calculated   animated flow diagram filled in with YOUR values
  3. Your estimate         rent, calibrated range, what drives the estimate
  4. Model performance     test-set results from reports/*.csv, like with like

Every prediction goes through the same RentPredictor (validation + model) as the REST API
in api/main.py, so the app and the API always agree. Every model name shown here is read
from the deployed model and its metadata, never typed in by hand.
Pages share the input and the result through st.session_state ("raw" and "bd").
"""
import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.features import KEYWORDS, LABELS
from src.predictor import LIMITS, RentPredictor

REPORTS = Path("reports")
ACCENT, ACCENT_LIGHT, GREY, GREY_LIGHT, RED = "#2563eb", "#bfdbfe", "#64748b", "#cbd5e1", "#b91c1c"
SECONDS_PER_CARD = 0.8          # animation speed on page 2

st.set_page_config(page_title="Sri Lanka Rent Estimator", page_icon="🏠", layout="wide")


# ================================================================== shared helpers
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


AMENITY_BOXES = [("has_ac", "Air conditioning"), ("has_parking", "Parking"), ("has_pool", "Swimming pool"),
                 ("has_gym", "Gym"), ("has_hot_water", "Hot water"), ("has_garden", "Garden")]
DEFAULTS = {"ptype": "House", "district": "Colombo", "location": None, "furnishing": "Not stated",
            "beds": 3, "baths": 2, "size": 1500, "land": 8.0, "description": ""}


def current_inputs() -> dict:
    """The form's values right now, read from session_state (the widgets' keys). Used both to
    make an estimate and to notice when the form has changed since the last estimate."""
    v = {k: st.session_state.get(k, d) for k, d in DEFAULTS.items()}
    return {"property_type": v["ptype"], "district": v["district"], "location": v["location"],
            "furnishing": v["furnishing"], "bedrooms": v["beds"], "bathrooms": v["baths"],
            "size_sqft": v["size"],
            "land_perches": 0.0 if v["ptype"] == "Apartment" else v["land"],   # land: houses only
            **{col: bool(st.session_state.get(col, False)) for col, _ in AMENITY_BOXES},
            **{kw: bool(st.session_state.get(kw, False)) for kw in KEYWORDS},
            "description": v["description"] or ""}


def is_outdated() -> bool:
    """True if any input changed after the last estimate (never show an old result for new inputs)."""
    return "raw" in st.session_state and current_inputs() != st.session_state["raw"]


def need_estimate():
    """Pages 2 and 3 need an up-to-date estimate. Returns it, or shows a way back to page 1."""
    bd = st.session_state.get("bd")
    if bd is None:
        st.info("No estimate yet. Describe a property first.")
    elif is_outdated():
        st.warning("**Outdated – press Estimate again.** The inputs changed after this estimate, "
                   "so the old result is hidden.", icon=":material/update:")
        bd = None
    if bd is None and st.button("Go to property details", icon=":material/arrow_back:"):
        st.switch_page(PAGES["details"])
    return bd


predictor = load_predictor()
meta, opt = predictor.meta, predictor.options
modes = meta["modes"]
plain = {m: plain_model_name(predictor.models[m]) for m in ["structured", "full"]}
st.session_state.setdefault("run", 0)      # increases on every estimate / replay (restarts animation)


# ================================================================== PAGE 1: PROPERTY DETAILS
def page_details():
    st.title("Property details")
    st.caption("Describe the home and press **Estimate rent**.")
    keep = {"persist_state": "session"}     # the form keeps its values when you switch pages

    # The widgets allow a wider range than the model accepts on purpose: the data contract in
    # RentPredictor.validate does the checking, so a bad value is stopped with a clear reason.
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            ptype = st.radio("Property type", opt["property_type"], horizontal=True,
                             index=opt["property_type"].index("House"), key="ptype", **keep)
            district = st.selectbox("District", opt["district"], index=opt["district"].index("Colombo"),
                                    key="district", **keep)
            areas = predictor.locations_by_district.get(district, opt["location"])
            if st.session_state.get("location") not in areas:    # district changed: reset the area
                st.session_state.pop("location", None)
            st.selectbox("Area", areas, key="location", **keep,
                                    help="Areas with fewer than 15 ads count as '<district> - other'.")
        with c2:
            st.number_input("Bedrooms", 0, 30, 3, key="beds", **keep,
                                   help="Accepted: %d–%d" % LIMITS["bedrooms"])
            st.number_input("Bathrooms", 0, 30, 2, key="baths", **keep,
                                    help="Accepted: %d–%d" % LIMITS["bathrooms"])
            st.selectbox("Furnishing", opt["furnishing"], key="furnishing", **keep,
                                      index=opt["furnishing"].index("Not stated"))
        with c3:
            st.number_input("Floor area (sqft)", 0, 100_000, 1500, step=50, key="size", **keep,
                                   help="Accepted: %d–%d sqft" % LIMITS["size_sqft"])
            # Land applies to houses only. The radio is not inside an st.form, so this updates at once.
            if ptype == "House":
                st.number_input("Land size (perches)", 0.0, 2000.0, 8.0, step=0.5, key="land", **keep,
                                help="Accepted: %d–%d perches." % LIMITS["land_perches"])
            else:
                st.caption("Land size does not apply to apartments (sent as 0).")

        st.markdown("**Amenities**")
        a = st.columns(6)
        for i, (col, label) in enumerate(AMENITY_BOXES):
            a[i].checkbox(label, key=col, **keep)

        with st.expander("More details (optional)"):
            k = st.columns(4)
            for i, kw in enumerate(KEYWORDS):
                k[i % 4].checkbox(LABELS[kw].strip("'"), key=kw, **keep)
            st.text_area(
                "Ad description", key="description", **keep, max_chars=10_000,
                placeholder="Paste the ad text for a sharper estimate, e.g. Brand new luxury "
                            "two-storey house with servant room, A/C, hot water ...",
                help="Used only for this estimate; it is not stored. Numbers and prices in it are "
                     "ignored. A keyword ticked above and also found here counts once.")

        if is_outdated():
            st.caption(":material/update: Inputs changed since the last estimate.")
        if st.button("Estimate rent", type="primary", width="stretch", icon=":material/calculate:"):
            raw = current_inputs()
            st.session_state["raw"] = raw
            st.session_state["bd"] = predictor.breakdown(raw)   # every step, for pages 2 and 3
            st.session_state["run"] += 1
            st.switch_page(PAGES["how"])


# ================================================================== PAGE 2: HOW IT'S CALCULATED
def flow_cards(bd, raw) -> list:
    """Six cards (icon, title, lines, style) filled in with the user's own values."""
    e = html.escape
    card1 = ("🏠", "Your property", [f"{e(raw['property_type'])} · {e(str(raw['location']))}",
                                     f"{raw['bedrooms']} bed · {raw['bathrooms']} bath · "
                                     f"{float(raw['size_sqft']):,.0f} sqft"], "done")
    if "stopped" in bd:
        return [card1, ("⛔", "Checks", ["Stopped: " + e(bd["stopped"])], "stopped"),
                *[(icon, title, ["Not reached"], "off") for icon, title in
                  [("📝", "Ad text"), ("🌲", "Two models"), ("⚖️", "Blend"), ("💰", "Your estimate")]]]
    row, res = bd["row"], bd["result"]
    checks = ["All values accepted"]
    if row["location"] != raw["location"]:
        checks.append(f"Area counted as {e(row['location'])}")
    n_warn = len(res["warnings"])
    if n_warn:
        checks.append(f"⚠ {n_warn} thing{'s' if n_warn > 1 else ''} to check (see your estimate)")
    if bd["mode"] == "full":
        n = len(bd["detected"])
        text = ("📝", "Ad text", [f"Found {n} detail{'s' if n != 1 else ''} (e.g. amenities)",
                                  f"Wording suggests ≈ {rs(bd['text_score_rent'])}"], "done")
    else:
        text = ("📝", "Ad text", ["Skipped", "No description pasted"], "off")
    many = len(bd["members"]) > 1
    lo80, hi80 = res["range_80_feb2023"]
    return [card1, ("✅", "Checks", checks, "done"), text,
            ("🌲", "Two models" if many else "Model",
             [f"{m['model']} {rs(m['rent'])}" for m in bd["members"]], "done"),
            ("⚖️", "Blend", ["Weighted mix of both", rs(res["rent_feb2023"])] if many
             else ["Single model", "Nothing to blend"], "done" if many else "off"),
            ("💰", "Your estimate", [f"<b>{rs(res['rent_feb2023'])}</b> / month",
                                     f"80% range {rs(lo80)} – {rs(hi80)}"], "done")]


def flow_html(cards, run: int) -> str:
    """2 rows of 3 cards in a 'snake': 1 → 2 → 3, down, then 4 → 5 → 6 drawn right to left,
    so the arrows never jump back. CSS-only animation: each card fades in and glows in turn.
    `run` makes the keyframe names new on every estimate/replay, so the animation restarts."""
    styles = {"done": (ACCENT, "#ffffff", "#0f172a"), "off": (GREY_LIGHT, "#f8fafc", "#94a3b8"),
              "stopped": (RED, "#fef2f2", "#7f1d1d")}
    # grid positions (row, column) on a 5-column grid: card, arrow, card, arrow, card
    spots = [(1, 1), (1, 3), (1, 5), (3, 5), (3, 3), (3, 1)]
    arrows = [("→", 1, 2), ("→", 1, 4), ("↓", 2, 5), ("←", 3, 4), ("←", 3, 2)]
    t = SECONDS_PER_CARD
    parts = []
    for i, ((icon, title, lines, kind), (r, c)) in enumerate(zip(cards, spots, strict=True)):
        border, bg, fg = styles[kind]
        body = "".join(f"<p>{line}</p>" for line in lines)
        parts.append(f'<div class="card" style="grid-row:{r}; grid-column:{c}; border-color:{border}; '
                     f'background:{bg}; color:{fg}; animation-delay:{i * t:.1f}s, {i * t:.1f}s">'
                     f'<div class="head"><span class="icon">{icon}</span>{i + 1} · {title}</div>'
                     f"{body}</div>")
    for i, (sym, r, c) in enumerate(arrows):
        parts.append(f'<div class="arrow" style="grid-row:{r}; grid-column:{c}; '
                     f'animation-delay:{(i + 0.6) * t:.1f}s">{sym}</div>')
    css = f"""
<style>
@keyframes in{run} {{ from {{opacity:0; transform:translateY(10px)}} to {{opacity:1; transform:none}} }}
@keyframes glow{run} {{ 0%,100% {{box-shadow:0 1px 2px rgba(15,23,42,.06)}}
                        50% {{box-shadow:0 0 0 5px rgba(37,99,235,.25)}} }}
.flow {{display:grid; grid-template-columns:1fr 40px 1fr 40px 1fr; grid-template-rows:auto 34px auto;
        font-family:"Source Sans 3", "Source Sans Pro", sans-serif;}}
.card {{border:2px solid; border-radius:12px; padding:14px 16px; min-height:112px; opacity:0;
        animation: in{run} .5s ease-out forwards, glow{run} {t * 1.5:.1f}s ease-in-out;}}
.card .head {{font-weight:700; font-size:16px; margin-bottom:6px;}}
.card .icon {{font-size:20px; margin-right:8px;}}
.card p {{margin:2px 0; font-size:14.5px; line-height:1.4;}}
.arrow {{display:flex; align-items:center; justify-content:center; font-size:24px; color:{GREY};
         opacity:0; animation: in{run} .4s ease-out forwards;}}
@media (prefers-reduced-motion: reduce) {{
  .card, .arrow {{animation:none !important; opacity:1 !important;}} }}
@media (max-width: 700px) {{
  .flow {{display:flex; flex-direction:column; gap:10px;}} .arrow {{display:none;}} }}
</style>"""
    return css + '<div class="flow">' + "".join(parts) + "</div>"


def page_how():
    st.title("How it's calculated")
    bd = need_estimate()
    if bd is None:
        return
    raw = st.session_state["raw"]
    st.caption("What happened to your inputs, step by step.")
    st.html(flow_html(flow_cards(bd, raw), st.session_state["run"]))

    c1, c2, _ = st.columns([1, 2, 3])
    c1.button("Replay", icon=":material/replay:",
              on_click=lambda: st.session_state.update(run=st.session_state["run"] + 1))
    if "stopped" in bd:
        if c2.button("Fix the inputs", type="primary", icon=":material/arrow_back:"):
            st.switch_page(PAGES["details"])
    elif c2.button("See your estimate →", type="primary"):
        st.switch_page(PAGES["estimate"])

    if "stopped" not in bd:
        with st.expander("Learn more"):
            members = " + ".join(f"{m['weight']:.2f} × log({m['model']})" for m in bd["members"])
            st.markdown(
                f"- **Checks** use the same limits as the data cleaning (e.g. bedrooms "
                f"{LIMITS['bedrooms'][0]}–{LIMITS['bedrooms'][1]}), so the model only sees inputs like "
                "its training data.\n"
                "- **Ad text:** keywords are found with the same rules as in training. A TF-IDF + Ridge "
                "model turns the wording into a *text score* (its own guess of the rent), which the "
                "models use as one more input.\n"
                f"- **Blend:** both models predict log(rent). Ridge combines them: log(rent) = "
                f"{members} {bd['intercept']:+.3f}, then converted back to rupees.\n"
                "- The app and the REST API run exactly this code (src/predictor.py).")


# ================================================================== PAGE 3: YOUR ESTIMATE
def page_estimate():
    st.title("Your estimate")
    bd = need_estimate()
    if bd is None:
        return
    if "stopped" in bd:
        st.error(f"Input not accepted: {bd['stopped']}")
        if st.button("Fix the inputs", icon=":material/arrow_back:"):
            st.switch_page(PAGES["details"])
        return
    res, mode = bd["result"], bd["mode"]
    for w in res["warnings"]:             # odd but possible inputs: estimate made, but say so
        st.warning(w, icon=":material/warning:")

    c1, c2 = st.columns(2)
    c1.metric("Feb 2023 prices", f"{rs(res['rent_feb2023'])} / month", border=True)
    c2.metric(f"CCPI-adjusted, {res['ccpi_month']}", f"{rs(res['rent_ccpi_adjusted_estimate'])} / month",
              border=True)

    with st.container(border=True):
        st.markdown("**Likely range**")
        lo50, hi50 = res["range_50_feb2023"]
        lo80, hi80 = res["range_80_feb2023"]
        bands = pd.DataFrame([{"range": "80% range", "lo": lo80, "hi": hi80},
                              {"range": "50% range", "lo": lo50, "hi": hi50}])
        chart = (alt.Chart(bands).mark_bar(height=28, cornerRadius=4).encode(
                     x=alt.X("lo:Q", title="Monthly rent, Feb 2023 prices (Rs)",
                             axis=alt.Axis(format=",.0f"), scale=alt.Scale(zero=False, padding=20)),
                     x2="hi:Q",
                     color=alt.Color("range:N", scale=alt.Scale(domain=["80% range", "50% range"],
                                                                range=[ACCENT_LIGHT, ACCENT]),
                                     legend=alt.Legend(title=None, orient="top")),
                     tooltip=["range", alt.Tooltip("lo:Q", format=",.0f", title="from"),
                              alt.Tooltip("hi:Q", format=",.0f", title="to")])
                 + alt.Chart(pd.DataFrame({"lo": [res["rent_feb2023"]]}))
                     .mark_tick(color="#0f172a", thickness=3, size=44).encode(x="lo:Q"))
        st.altair_chart(chart, width="stretch", height=110)
        st.write(f"Most likely between **{rs(lo50)} and {rs(hi50)}**; very likely between "
                 f"{rs(lo80)} and {rs(hi80)}. On ads the model never saw, the real rent fell inside the "
                 f"dark bar {modes[mode]['test_coverage_50']:.0%} of the time and inside the light bar "
                 f"{modes[mode]['test_coverage_80']:.0%} of the time.")

    with st.container(border=True):
        st.markdown("**What drives this estimate**")
        f = pd.DataFrame(res["top_factors"]).head(5)
        f["label"] = f["effect_pct"].map(lambda e: f"{e:+.0f}%")
        f["direction"] = f["effect_pct"].map(lambda e: "raises" if e > 0 else "lowers")
        base = alt.Chart(f).encode(y=alt.Y("feature:N", sort=None, title=None,
                                           axis=alt.Axis(labelLimit=260, labelFontSize=13)))
        # pad the x-range by 25% on each used side, so the +x% / -x% labels never hit the axis labels
        lo, hi = min(0.0, f["effect_pct"].min()), max(0.0, f["effect_pct"].max())
        pad = 0.25 * (hi - lo)
        bars = base.mark_bar(cornerRadius=3).encode(
            x=alt.X("effect_pct:Q", title="Effect compared with an average ad (%)",
                    scale=alt.Scale(domain=[lo - pad if lo < 0 else 0, hi + pad if hi > 0 else 0])),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises", "lowers"],
                                                           range=[ACCENT, GREY_LIGHT]), legend=None),
            tooltip=["feature", alt.Tooltip("effect_pct:Q", format="+.1f", title="effect %")])
        # +x% labels to the right of rising bars, -x% labels to the left of falling bars
        text = base.encode(x="effect_pct:Q", text="label:N")
        up = text.mark_text(dx=6, align="left", fontSize=13).transform_filter("datum.effect_pct > 0")
        down = text.mark_text(dx=-6, align="right", fontSize=13).transform_filter("datum.effect_pct <= 0")
        st.altair_chart(bars + up + down, width="stretch", height=50 * len(f) + 70)
        said = [f"**{t['feature']}** {t['direction']} it by {abs(t['effect_pct']):.0f}%"
                for t in f.head(2).to_dict("records")]
        st.write("Compared with an average ad, " + " and ".join(said) + ".")

    with st.expander("Learn more: how the factors are computed"):
        st.markdown(
            "Both models predict log(rent), so their SHAP values add up. For each input, the blend's "
            "SHAP value = Ridge weight × LightGBM's SHAP + Ridge weight × CatBoost's SHAP. Everything the "
            "pasted description changed (its wording score and any keywords found in it) is summed into "
            "one factor, **Ad description text**. A SHAP value s multiplies the rent by exp(s), so the "
            "chart shows (exp(s) − 1) × 100%. These explain what the **model** learned from ads, not "
            "what causes rents.")
    with st.expander("Learn more: which model made this estimate"):
        st.markdown(f"- **Mode:** {res['mode']} ({plain[mode]})\n"
                    f"- **Model version:** `{res['model_version']}`")
        if bd["detected"]:
            st.markdown("- **Found in the description:** " + ", ".join(bd["detected"]))
    with st.expander("Learn more: the two prices"):
        st.markdown(
            "The model learned from ads posted **Sep 2022 – Apr 2023**, a time of high inflation. Every "
            "rent was converted to **February 2023 prices** with the official Colombo Consumer Price "
            "Index (CCPI), so ads from different months are comparable.\n\n"
            f"The second price scales the estimate by the CCPI change up to {res['ccpi_month']} "
            f"(× {meta['ccpi_factor_to_latest']:.3f}). The CCPI measures **general** prices, not rents, "
            "so treat it as a rough guide. Both are **asking** rents, which can differ from agreed rents.")

    if st.button("Start a new estimate", icon=":material/edit:"):
        st.switch_page(PAGES["details"])


# ================================================================== PAGE 4: MODEL PERFORMANCE
SHORT = {"Linear Regression (baseline)": "Linear Regression", "Decision Tree (baseline)": "Decision Tree"}


def chart_label(name: str) -> str:
    if name.startswith("v2 deployed"):
        return "★ Deployed model"
    if name.startswith("v1"):
        return "Previous model (v1)"
    return SHORT.get(name, name)


def significance_chart(significance, m):
    """Paired-bootstrap intervals, like with like only."""
    s = significance.copy()
    s["group"] = s["model"].map(lambda n: "With description" if "with ad description" in n else "Form only")
    s = s[s["group"] == s["compared_with"].map(m.set_index("model")["inputs"])].copy()
    s["vs"] = s["group"].map({"With description": "", "Form only": "Form only: "}) \
        + "vs " + s["compared_with"].map(chart_label)
    s["verdict"] = s.apply(lambda r: "deployed model better" if r["ci95_low"] > 0 else
                           "deployed model worse" if r["ci95_high"] < 0 else "no clear difference", axis=1)
    base = alt.Chart(s).encode(y=alt.Y("vs:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)))
    color = alt.Color("verdict:N", scale=alt.Scale(
        domain=["deployed model better", "no clear difference", "deployed model worse"],
        range=[ACCENT, GREY_LIGHT, GREY]), legend=alt.Legend(title=None, orient="top"))
    chart = (base.mark_rule(strokeWidth=3).encode(
                 x=alt.X("ci95_low:Q", title="Rs saved per ad by the deployed model (95% interval)"),
                 x2="ci95_high:Q", color=color)
             + base.mark_point(filled=True, size=80).encode(
                 x="mae_gain_lkr:Q", color=color,
                 tooltip=["compared_with", alt.Tooltip("mae_gain_lkr:Q", format=",.0f", title="gain Rs"),
                          alt.Tooltip("ci95_low:Q", format=",.0f"),
                          alt.Tooltip("ci95_high:Q", format=",.0f")])
             + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(x="x:Q"))
    return chart, len(s)


def why_blend_text(selection) -> str:
    """The reason for the deployed choice, written from the validation numbers (not by hand)."""
    by_month = [c for c in selection.columns if c.startswith("mae_")]
    lines = []
    for key, label in [("structured", "Form only"), ("full", "With description")]:
        rows = selection[selection["mode"] == key].set_index("candidate")
        chosen = modes[key]["model"]
        singles = rows.loc[[c for c in ["LightGBM", "CatBoost"] if c in rows.index]]
        best = singles["cv_mae_lkr"].idxmin()
        line = (f"- **{label}:** {plain[key]}: validation MAE {rs(rows.loc[chosen, 'cv_mae_lkr'])}; "
                f"best single model ({best}): {rs(rows.loc[best, 'cv_mae_lkr'])}")
        if by_month and chosen != best:
            gaps = [rows.loc[best, c] - rows.loc[chosen, c] for c in by_month]
            line += (f". The blend was better in **{sum(g > 0 for g in gaps)} of {len(by_month)}** "
                     f"validation months (by {rs(min(gaps))} to {rs(max(gaps))})")
        lines.append(line + ".")
    return ("The setup was fixed **before** the test months were opened, by the lowest month-by-month "
            "validation error, so it was not chosen by looking at test results.\n" + "\n".join(lines))


def page_performance():
    metrics, significance, selection = load_reports()
    st.title("Model performance")
    st.caption(f"Measured once on {meta['n_test']:,} ads from Feb–Apr 2023 that the models never saw "
               f"(trained on {meta['n_train']:,} earlier ads).")

    m = metrics.copy()
    m["inputs"] = m["features"].map({"full": "With description", "structured": "Form only",
                                     "v1": "Form only"})
    m["label"] = m["model"].map(chart_label)
    m["role"] = m["model"].map(lambda n: "deployed" if n.startswith("v2") else "other")
    full_m = m[m["model"].str.startswith("v2 deployed, with")].iloc[0]
    form_m = m[m["model"].str.startswith("v2 deployed, form")].iloc[0]
    lin = m[(m["model"] == "Linear Regression (baseline)") & (m["inputs"] == "With description")].iloc[0]

    # ---- KPI cards
    k1, k2, k3 = st.columns(3)
    k1.metric("Average error, deployed model", rs(full_m["MAE_LKR"]), border=True,
              help="Mean absolute error per ad when a description is given.")
    k1.caption(f"With description · form only: {rs(form_m['MAE_LKR'])}")
    k2.metric("Lower error than Linear Regression", f"{1 - full_m['MAE_LKR'] / lin['MAE_LKR']:.0%}",
              border=True, help="Both models were given the same inputs (form + description).")
    k2.caption(f"{rs(full_m['MAE_LKR'])} vs {rs(lin['MAE_LKR'])}, same inputs")
    k3.metric("80% range coverage", f"{modes['full']['test_coverage_80']:.0%}", border=True,
              help="Share of test ads whose real rent fell inside the 80% range.")
    k3.caption(f"Promised 80% · form only: {modes['structured']['test_coverage_80']:.0%}")

    # ---- headline chart: like with like, toggle between input types
    with st.container(border=True):
        top_l, top_r = st.columns([3, 2])
        top_l.markdown("**Deployed model vs other models, same inputs**")
        group = top_r.segmented_control("Inputs", ["With description", "Form only"],
                                        default="With description", required=True,
                                        label_visibility="collapsed", key="perf_group")
        g = m[m["inputs"] == group].sort_values("MAE_LKR")
        bars = alt.Chart(g).mark_bar(cornerRadius=3).encode(
            x=alt.X("MAE_LKR:Q", title="Average error per ad (Rs), lower is better",
                    axis=alt.Axis(format=",.0f")),
            y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
            color=alt.Color("role:N", scale=alt.Scale(domain=["deployed", "other"],
                                                      range=[ACCENT, GREY_LIGHT]), legend=None),
            tooltip=["model", alt.Tooltip("MAE_LKR:Q", format=",.0f", title="MAE Rs"),
                     alt.Tooltip("median_APE_%:Q", format=".1f", title="median % error"),
                     alt.Tooltip("R2:Q", format=".3f")])
        text = bars.mark_text(align="left", dx=5, fontSize=12).encode(
            text=alt.Text("MAE_LKR:Q", format=",.0f"), color=alt.value("#0f172a"))
        st.altair_chart(bars + text, width="stretch", height=max(42 * len(g) + 60, 170))
        st.caption("With description: every model got the form and the ad text. Form only: the baselines "
                   "were not trained without the text, so the deployed model is compared with the previous "
                   "model (v1).")

    # ---- details in expanders
    with st.expander("Which differences are real?"):
        chart, n = significance_chart(significance, m)
        st.altair_chart(chart, width="stretch", height=36 * n + 60)
        st.caption("Paired bootstrap: the test ads were resampled 2,000 times. If a line crosses the "
                   "dashed zero line, the difference could be luck.")
        txt = significance[significance["model"].str.startswith("v2 deployed, with")
                           & significance["compared_with"].str.startswith("v2 deployed, form")]
        if len(txt):
            r = txt.iloc[0]
            if r["ci95_low"] > 0:
                st.markdown(f"**Does the ad description help?** Yes: it saves {rs(r['mae_gain_lkr'])} "
                            f"per ad on average ({rs(r['ci95_low'])} – {rs(r['ci95_high'])}, 95% interval).")
            else:
                st.markdown(f"**Does the ad description help?** Not clearly: difference "
                            f"{rs(r['mae_gain_lkr'])} per ad, 95% interval {rs(r['ci95_low'])} to "
                            f"{rs(r['ci95_high'])}, which includes zero.")
        cat = significance[significance["model"].str.startswith("v2 deployed, with")
                           & (significance["compared_with"] == "CatBoost (tuned)")]
        if len(cat) and cat.iloc[0]["ci95_low"] <= 0 <= cat.iloc[0]["ci95_high"]:
            r = cat.iloc[0]
            st.warning(f"**Honest result:** on the test months the deployed blend is **not** significantly "
                       f"better than tuned CatBoost alone (difference {rs(r['mae_gain_lkr'])}, 95% interval "
                       f"{rs(r['ci95_low'])} to {rs(r['ci95_high'])}). See *Why a blend?* below.")

    with st.expander("Why a blend?"):
        by_month = [c for c in selection.columns if c.startswith("mae_")]
        show = selection.copy()
        show["mode"] = show["mode"].map({"full": "With description", "structured": "Form only"})
        show = show.rename(columns={"mode": "Inputs", "candidate": "Candidate",
                                    "cv_mae_lkr": "Validation MAE (mean)",
                                    **{c: f"MAE {c[4:]}" for c in by_month}})
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%,.0f")
                                    for c in show.columns if "MAE" in c})
        st.markdown(why_blend_text(selection))

    with st.expander("Can you trust the ranges?"):
        cov = pd.DataFrame([{"range": f"{'Form only' if k == 'structured' else 'With description'} · "
                                      f"{p}% range",
                             "promised": p / 100, "achieved": modes[k][f"test_coverage_{p}"]}
                            for k in ["structured", "full"] for p in (50, 80)])
        y = alt.Y("range:N", sort=None, title=None, axis=alt.Axis(labelLimit=260))
        cov_chart = (alt.Chart(cov).mark_bar(color=ACCENT, cornerRadius=3).encode(
                         x=alt.X("achieved:Q", title="Share of test ads with the real rent inside the range",
                                 axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                         y=y, tooltip=["range", alt.Tooltip("achieved:Q", format=".1%")])
                     + alt.Chart(cov).mark_tick(color="#0f172a", thickness=3, size=30)
                         .encode(x="promised:Q", y=y))
        st.altair_chart(cov_chart, width="stretch", height=200)
        st.caption("Black tick = what the range promises; blue bar = what happened on the test ads.")

    with st.expander("How were the models tested?"):
        st.markdown(
            "- **Time split:** trained on ads posted before 1 Feb 2023, tested on ads from Feb–Apr 2023.\n"
            "- **Tuning and selection** used only the training months, month by month "
            "(train Sep–Oct → check Nov; Sep–Nov → Dec; Sep–Dec → Jan).\n"
            "- **Same budget:** Random Forest, LightGBM and CatBoost each tried "
            f"{meta['n_trials_per_model']} random settings on the same folds.\n"
            "- **Test used once**, after every choice had been made.\n"
            "- **No price in the text:** about 1 ad in 9 states its own rent in the description. Every "
            "number and price word (Rs, lakhs, 75k, per month ...) is removed before the text is used, "
            "in training and in the app, so the model cannot simply read the answer.\n"
            "- **Quality gate:** a new model replaces the old one only if it is more accurate "
            "(reports/gate_log.csv).")

    st.divider()
    st.caption(
        f"Model version `{predictor.version}` (SHA-256 of models/model.joblib; same as the API's /version "
        f"and reports/gate_log.csv) · trained {meta['trained_at'][:10]}.  \n"
        "Data: Sri Lanka Property Ads Dataset (O. Mudannayake, Kaggle, ODC-By), ikman.lk asking rents "
        "Sep 2022 – Apr 2023; Colombo Consumer Price Index (DCS). Not a valuation.")


# ================================================================== NAVIGATION
PAGES = {
    "details": st.Page(page_details, title="Property details", icon=":material/home:",
                       url_path="details", default=True),
    "how": st.Page(page_how, title="How it's calculated", icon=":material/account_tree:", url_path="how"),
    "estimate": st.Page(page_estimate, title="Your estimate", icon=":material/payments:",
                        url_path="estimate"),
    "performance": st.Page(page_performance, title="Model performance", icon=":material/insights:",
                           url_path="performance"),
}
if __name__ == "__main__":       # Streamlit runs this file as __main__; tests can import the pages
    nav = st.navigation(list(PAGES.values()), position="sidebar")
    with st.sidebar:
        st.markdown("### 🏠 Sri Lanka Rent Estimator")
        model_line = (plain["full"] if plain["full"] == plain["structured"] else
                      f"{plain['structured']} (form only) · {plain['full']} (with description)")
        st.caption(f"**Model:** {model_line}  \n"
                   f"Learned from {meta['n_rows']:,} ikman.lk ads, {meta['data_period']}.")
    nav.run()
