# 🏠 Sri Lanka Rent Estimator

> CM3720 Machine Learning – Continuous Assessment · <Your name> · <Index number>

Estimates the monthly rent of a house or apartment in Sri Lanka from its type, location, size,
rooms, furnishing and amenities, using ~16,000 ikman.lk rental ads (2022–23), adjusted for
inflation with the official Colombo Consumer Price Index (CCPI).

| | Link |
|---|---|
| 🌐 Live app | <add after deployment> |
| 📊 Published dataset | <add after publishing on Kaggle> |

## Data
- Rental ads: Oshan Mudannayake. (2022). *Sri Lanka Property Ads Dataset* [Data set]. Kaggle.
  https://doi.org/10.34740/KAGGLE/DS/2369689 (ODC-By)
- Inflation: Colombo Consumer Price Index (DCS), values from CBSL releases – `data/external/ccpi_monthly.csv`
- Details: [DATA_CARD.md](DATA_CARD.md)

## Run it yourself
```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
# download properties.csv from the Kaggle link above into data/raw/
python src/prepare_data.py        # -> data/processed/rentals_clean.csv
python src/train.py               # -> models/, reports/
streamlit run app.py              # (app added in the next step)
```
