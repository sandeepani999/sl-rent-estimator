# 🏠 Sri Lanka Rent Estimator

> CM3720 Machine Learning – Continuous Assessment · Nawarathna M.G.R.S. · 235524F

Estimates the monthly rent of a house or apartment in Sri Lanka from its type, location, size,
rooms, furnishing and amenities, and (optionally) the text of the ad. Trained on 16,366 cleaned
ikman.lk rental ads (Sep 2022 – Apr 2023) with a **stacked ensemble of LightGBM and CatBoost**,
adjusted for inflation with the official **Colombo Consumer Price Index**.
Built following MLOps practices: data contracts, versioned models with a quality gate,
a containerised REST API, CI and drift monitoring.

| | Link |
|---|---|
| 🌐 Web app (Streamlit dashboard: Property details · How it is calculated · Your estimate · Model performance) | <https://sl-rent-estimator-cqcs8p9zc2uyshz3rqww9j.streamlit.app/> |
| 🔌 REST API (FastAPI, Docker) | Built and smoke-tested by CI on every push; run locally with Docker (see below). Not publicly hosted: the free Render and Azure plans need a card or verification that was not available. |
| 📊 Published dataset (Kaggle) | <https://www.kaggle.com/datasets/rashminawarathna/sri-lanka-rental-prices-2022-23-ccpi-adjusted> |

## Results (test set: 5,626 ads from Feb–Apr 2023, never seen in training or tuning)

Every model is tuned with the **same budget** (20 random-search trials) and selected by
**chronological cross-validation** inside the training months (train Sep–Oct → validate Nov,
Sep–Nov → Dec, Sep–Dec → Jan). The test months were scored **once**, after all choices were made.
Feature set "full" = form fields + 11 keyword flags + a stacked text score (TF-IDF + Ridge,
out-of-fold), "form only" = what a user types into the form. Numbers and price words are
removed from the ad text before any text feature is made (about 1 ad in 9 states its own rent).

| Model | Features | MAE (Rs) | RMSE (Rs) | MAPE % | Median APE % | R² |
|---|---|---|---|---|---|---|
| Linear Regression (baseline) | full | 42,373 | 119,251 | 28.8 | 20.0 | 0.635 |
| Decision Tree (baseline) | full | 45,621 | 116,164 | 35.1 | 21.7 | 0.653 |
| LightGBM (default) | full | 37,194 | 94,644 | 26.8 | 18.8 | 0.770 |
| CatBoost (default) | full | 36,789 | 92,823 | 26.6 | 18.6 | 0.779 |
| Random Forest (tuned) | full | 36,637 | 97,597 | 27.7 | 18.9 | 0.755 |
| LightGBM (tuned) | full | 36,843 | 92,563 | 26.6 | 18.6 | 0.780 |
| CatBoost (tuned) | full | 36,615 | 93,451 | 26.7 | 18.7 | 0.776 |
| **Deployed, with ad description**: stacked LightGBM + CatBoost | full | **36,527** | **90,660** | 26.7 | 18.5 | **0.789** |
| **Deployed, form only**: stacked LightGBM + CatBoost | form only | 39,595 | 99,006 | 29.5 | 19.7 | 0.748 |
| v1 (first model): tuned CatBoost, no text | v1 | 41,315 | 102,672 | 30.8 | 20.4 | 0.729 |

What the numbers show (paired bootstrap, 2,000 resamples, `reports/significance.csv`):
- The ad text helps: with the description the deployed model is Rs 2.0k–4.1k more accurate (MAE)
  than form only, and Rs 3.5k–6.1k better than v1 (95% intervals).
- Both deployed modes beat their baselines: with description vs Linear Regression Rs 4.2k–7.7k,
  form only vs v1 Rs 0.9k–2.4k.
- The stack had the best cross-validation score in both modes (`reports/model_selection.csv`), so
  it was deployed. On the test months it is **not** significantly different from tuned CatBoost
  alone (difference Rs −0.4k to +0.5k): the ensemble mainly gives a lower RMSE (fewer large errors).
- Ranges are calibrated: the "50% range" contained the true rent for 50% of test ads and the
  "80% range" for 80–81%.
- Sensitivity (`reports/sensitivity.csv`): adding back the 52 test ads removed by the rent/sqft
  filter raises the MAE from Rs 36,527 to Rs 38,141 (with description).

### Price-leak fix: old vs new model (honest comparison)

The first v2 model (`8050a11afbc7`) built its text features from descriptions that still
contained the stated rent. The current model (`a738de4d84b4`) was retrained with every number and
price word removed, in training and in the app/API. Same test ads:

| | Old (prices in text) | New (prices removed) |
|---|---|---|
| With description, MAE | Rs 36,622 | Rs 36,527 |
| Form only, MAE | Rs 39,334 | Rs 39,595 |
| Gain from the description (95% CI) | Rs 1.7k–3.7k | Rs 2.0k–4.1k |

The old scores turned out **not** to be inflated: the text model was not relying on the stated
prices. The form-only model is Rs 261 worse (95% CI Rs 26–471), because tuning picked different
settings. The quality gate therefore rejected the new model; it was promoted with a logged
override (`reports/gate_log.csv`), because a model whose text features can read the answer must
not stay in production.

## Architecture

```mermaid
flowchart LR
    A[ikman.lk ads<br/>Kaggle, ODC-By] --> B[prepare_data.py<br/>clean · de-duplicate · CCPI-adjust]
    C[CCPI index<br/>DCS / CBSL] --> B
    B --> D[train.py<br/>baselines · ensembles · tuning]
    D --> E[models/challenger]
    E --> F{gate.py<br/>champion vs challenger}
    F -- better --> G[models/ champion]
    G --> H[Streamlit app<br/>Streamlit Cloud]
    G --> I[FastAPI in Docker]
    J[GitHub Actions CI<br/>lint · tests · Docker smoke test] -- checks pass --> I
    I --> K[prediction logs<br/>/monitoring/summary]
    K --> L[drift_check.py<br/>Evidently]
    L -- drift --> D
```

## MLOps practices

| Practice | How it is done here |
|---|---|
| **Reproducibility** | Pinned `requirements*.txt`; `prepare_data.py` → `train.py` rebuild everything from the raw data; fixed random seeds |
| **Leakage prevention** | Time-based split; reposts removed keeping the earliest; cleaning statistics fitted on training months only; numbers and prices removed from ad text; out-of-fold text score |
| **Data contract** | `src/predictor.py` + Pydantic: types, ranges and allowed categories; unknown fields rejected (e.g. sending the rent as an input) |
| **Experiment tracking** | `reports/metrics.csv` (all models), `reports/tuning_trials.csv` (every trial and fold), `reports/model_selection.csv`, `reports/significance.csv` |
| **Model versioning + quality gate** | Model version = SHA-256 of the model file; `src/gate.py` promotes a challenger only if it beats the champion (or with an explicit, logged `--override`); decisions in `reports/gate_log.csv` |
| **Serving** | FastAPI (`/health`, `/version`, `/predict`, `/predict/batch`, `/monitoring/summary`) in a non-root Docker container |
| **CI** | GitHub Actions: ruff lint, 78 pytest tests (incl. the dashboard pages), Docker build + smoke test on every push |
| **CD** | Streamlit Community Cloud redeploys the app from `main`; `render.yaml` is ready for an API host |
| **Monitoring** | Structured JSON log per prediction; `/monitoring/summary`; scheduled health check every 6 h (`monitor.yml`); Evidently drift reports (`monitoring/drift_check.py`) |

## Project structure

```
├── app.py                      Streamlit dashboard, 4 pages (form, animated flow, estimate, performance)
├── api/main.py                 FastAPI REST API
├── src/
│   ├── prepare_data.py         cleaning, leakage-safe statistics, CCPI adjustment
│   ├── features.py             text flags shared by training and serving
│   ├── models.py               ensemble + text model classes
│   ├── train.py                baselines, chronological CV tuning, stacking -> challenger
│   ├── gate.py                 champion vs challenger quality gate
│   └── predictor.py            shared data contract + prediction (app and API)
├── monitoring/
│   ├── drift_check.py          Evidently drift report + quality by month
│   └── replay.py               sends normal / buggy / drifted traffic to the live API
├── tests/                      data contract, predictor, API, gate, drift
├── notebooks/01_eda.ipynb      exploratory data analysis
├── data/external/ccpi_monthly.csv   official CCPI values with sources
├── data/processed/rentals_clean.csv cleaned dataset (published on Kaggle)
├── models/                     champion model + metadata
├── reports/                    metrics, tuning log, gate log, drift summaries, figures
├── Dockerfile, render.yaml     API container (and an optional Render blueprint)
├── .github/workflows/          ci.yml, monitor.yml
└── DATA_CARD.md                dataset documentation
```

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate                      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# download properties.csv from the Kaggle dataset below into data/raw/
python -m src.prepare_data                  # -> data/processed/rentals_clean.csv
python -m src.train                         # -> models/challenger/, reports/ (about 1.5 h)
python -m src.gate                          # promote the challenger if it beats the champion

streamlit run app.py                        # web app
uvicorn api.main:app --reload               # API at http://127.0.0.1:8000/docs
pytest                                      # all tests
python -m monitoring.drift_check            # drift: training months vs test months
python -m monitoring.drift_check --current simulated
python -m monitoring.replay --url http://127.0.0.1:8000 --mode bugs --rows 100
```

Docker: `docker build -t sl-rent-api .` then `docker run -p 8000:8000 sl-rent-api`.

## Data

- Rental ads: Oshan Mudannayake. (2022). *Sri Lanka Property Ads Dataset* [Data set]. Kaggle.
  https://doi.org/10.34740/KAGGLE/DS/2369689 (ODC-By)
- Inflation: Colombo Consumer Price Index (Department of Census and Statistics), values from
  Central Bank of Sri Lanka releases (`data/external/ccpi_monthly.csv`)
- Full description and limitations: [DATA_CARD.md](DATA_CARD.md)

## Limitations

Asking prices, not agreed rents · ads cover only six months · the CCPI-adjusted figure is an
indicative estimate (general prices, not rents) · most ads are from Colombo and Gampaha.

## References

- Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. NeurIPS.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. NeurIPS.
- Wolpert, D. H. (1992). Stacked generalization. Neural Networks, 5(2).
- MLOps workshop series, CM3720 (University of Moratuwa).
- Libraries: pandas, NumPy, scikit-learn, CatBoost, LightGBM, FastAPI, Pydantic, Streamlit, Evidently, pytest.
- AI assistance: Claude (Anthropic) was used for guidance and code templates; all code was reviewed and run by the author.
