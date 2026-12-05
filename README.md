# 🏠 Sri Lanka Rent Estimator

> CM3720 Machine Learning – Continuous Assessment · <Your name> · <Index number>

Estimates the monthly rent of a house or apartment in Sri Lanka from its type, location, size,
rooms, furnishing and amenities. Trained on 16,366 cleaned ikman.lk rental ads (Sep 2022 – Apr 2023)
with a tuned **CatBoost** model, adjusted for inflation with the official **Colombo Consumer Price Index**.
Built and deployed following MLOps practices: data contracts, versioned models with a quality gate,
a containerised REST API, CI/CD and drift monitoring.

| | Link |
|---|---|
| 🌐 Web app (Streamlit) | <https://sl-rent-estimator-cqcs8p9zc2uyshz3rqww9j.streamlit.app/> |
| 🔌 REST API (FastAPI on Render) | <https://YOUR-API.onrender.com/docs> |
| 📊 Published dataset (Kaggle) | <https://www.kaggle.com/datasets/YOUR-USER/YOUR-DATASET> |

> The free API sleeps after 15 minutes without traffic; the first request then takes about a minute.

## Results (test set: 5,626 ads from Feb–Apr 2023, never seen in training)

| Model | MAE (Rs) | RMSE (Rs) | MAPE % | R² |
|---|---|---|---|---|
| Linear Regression (baseline) | 52,413 | 175,173 | 35.0 | 0.212 |
| Decision Tree (baseline) | 47,520 | 114,847 | 39.1 | 0.661 |
| Random Forest | 41,344 | 103,904 | 33.1 | 0.723 |
| LightGBM | 42,862 | 107,912 | 31.6 | 0.701 |
| CatBoost (default) | 41,618 | 103,627 | 30.7 | 0.724 |
| **CatBoost (tuned)** | **41,318** | **102,672** | 30.8 | **0.729** |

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
    G --> I[FastAPI in Docker<br/>Render]
    J[GitHub Actions CI<br/>lint · tests · Docker smoke test] -- checks pass --> I
    I --> K[prediction logs<br/>/monitoring/summary]
    K --> L[drift_check.py<br/>Evidently]
    L -- drift --> D
```

## MLOps practices

| Practice | How it is done here |
|---|---|
| **Reproducibility** | Pinned `requirements*.txt`; `prepare_data.py` → `train.py` rebuild everything from the raw data; fixed random seeds |
| **Leakage prevention** | Time-based split; reposts removed keeping the earliest; cleaning statistics fitted on training months only |
| **Data contract** | `src/predictor.py` + Pydantic: types, ranges and allowed categories; unknown fields rejected (e.g. sending the rent as an input) |
| **Experiment tracking** | `reports/metrics.csv` (all models), `reports/tuning_trials.csv` (every hyperparameter set) |
| **Model versioning + quality gate** | Model version = SHA-256 of the model file; `src/gate.py` promotes a challenger only if it beats the champion; decisions in `reports/gate_log.csv` |
| **Serving** | FastAPI (`/health`, `/version`, `/predict`, `/predict/batch`, `/monitoring/summary`) in a non-root Docker container |
| **CI** | GitHub Actions: ruff lint, 34 pytest tests, Docker build + smoke test on every push |
| **CD** | Render deploys `main` only after CI checks pass (`render.yaml`) |
| **Monitoring** | Structured JSON log per prediction; `/monitoring/summary`; scheduled health check every 6 h (`monitor.yml`); Evidently drift reports (`monitoring/drift_check.py`) |

## Project structure

```
├── app.py                      Streamlit web app
├── api/main.py                 FastAPI REST API
├── src/
│   ├── prepare_data.py         cleaning, leakage-safe statistics, CCPI adjustment
│   ├── train.py                baselines, ensembles, CatBoost tuning -> challenger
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
├── Dockerfile, render.yaml     API container and Render deployment
├── .github/workflows/          ci.yml, monitor.yml
└── DATA_CARD.md                dataset documentation
```

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate                      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# download properties.csv from the Kaggle dataset below into data/raw/
python src/prepare_data.py                  # -> data/processed/rentals_clean.csv
python src/train.py                         # -> models/challenger/, reports/
python -m src.gate                          # promote the challenger if it beats the champion

streamlit run app.py                        # web app
uvicorn api.main:app --reload               # API at http://127.0.0.1:8000/docs
pytest                                      # all tests
python -m monitoring.drift_check            # drift: training months vs test months
python -m monitoring.drift_check --current simulated
python -m monitoring.replay --url https://YOUR-API.onrender.com --mode bugs --rows 100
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
- MLOps workshop series, CM3720 (University of Moratuwa).
- Libraries: pandas, NumPy, scikit-learn, CatBoost, LightGBM, FastAPI, Pydantic, Streamlit, Evidently, pytest.
- AI assistance: Claude (Anthropic) was used for guidance and code templates; all code was reviewed and run by the author.
