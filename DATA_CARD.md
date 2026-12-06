# Data Card – Sri Lanka Rental Prices 2022-23 (CCPI-adjusted)

## Summary
Each row is one **house or apartment rental advertisement** posted on ikman.lk, a major Sri Lankan
classifieds platform, between September 2022 and April 2023. Each rent is also expressed
in **constant February 2023 prices** using the official Colombo Consumer Price Index (CCPI), and
as an **indicative November 2026 estimate**.

## Files
| File | Rows × columns | What it is |
|---|---|---|
| `rentals_clean.csv` | 16,366 × 33 | The dataset: cleaned rental ads with a `split` column (train/test) |
| `test_outliers.csv` | 52 × 33 | Test-month ads removed by the rent-per-sqft filter, kept for a sensitivity check |
| `ccpi_monthly.csv` | 10 × 5 | The monthly CCPI values used, with the method and source of each |

No missing values; `row_id` is unique.

## Licence and citation
Released under the **Open Data Commons Attribution License (ODC-By) v1.0**, the same licence as
the source. If you use it, credit both:
- this dataset: Nawarathna, M. G. R. S. (2026). *Sri Lanka Rental Prices 2022-23 (CCPI-adjusted)*
  [Data set]. Kaggle. https://www.kaggle.com/datasets/rashminawarathna/sri-lanka-rental-prices-2022-23-ccpi-adjusted. Code: https://github.com/sandeepani999/sl-rent-estimator
- the source: Oshan Mudannayake. (2022). *Sri Lanka Property Ads Dataset* [Data set]. Kaggle.
  https://doi.org/10.34740/KAGGLE/DS/2369689

## Sources
| Part | Source | Licence / terms |
|---|---|---|
| Rental ads | *Sri Lanka Property Ads Dataset* (Kaggle), compiled by Oshan Mudannayake from public ikman.lk ads. Cite as: Oshan Mudannayake. (2022). *Sri Lanka Property Ads Dataset* [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DS/2369689 | **ODC Attribution License (ODC-By)**: sharing and derived datasets allowed with attribution. The Kaggle page also states that ownership of the advertisements belongs to their original posters, so this derived dataset keeps no ad text, only structured facts and yes/no flags. |
| Price index | Colombo Consumer Price Index, compiled by the Department of Census and Statistics (DCS); values taken from Central Bank of Sri Lanka press releases and Weekly Economic Indicators (see `data/external/ccpi_monthly.csv`) | Official public statistics |

## Provenance
| Item | Value |
|---|---|
| Origin | Public rental ads on ikman.lk, collected by the dataset author (not by this project) |
| Source dataset | *Sri Lanka Property Ads Dataset*, Oshan Mudannayake, Kaggle, DOI [10.34740/KAGGLE/DS/2369689](https://doi.org/10.34740/KAGGLE/DS/2369689), licence ODC-By |
| Release used | Kaggle download `archive.zip` containing `properties.csv`, file timestamp inside the archive **2023-04-16 02:20:46** (the author's last update). Kaggle does not display a version number for this dataset, so the release is pinned by the checksum below. |
| Downloaded | 2026-12-04 23:26 (Asia/Colombo) |
| Raw file | `properties.csv`, **229,385,525 bytes**, 203,874 rows × 26 columns |
| SHA-256 | `30f0c910fa04b4a7ea8535ab79c5e59a4a2c4c7440b84231e17440ddff2a6c97` (CRC-32 `7bedd6b1`, matches the zip entry) |
| Posting dates covered | Raw file: 2022-09-07 to 2023-04-01 (UTC). This dataset: 2022-09-15 to 2023-04-02 (Asia/Colombo) |
| Inflation data | `data/external/ccpi_monthly.csv`: DCS Colombo Consumer Price Index from CBSL releases (source per month in the file) |
| Code | `src/prepare_data.py` and `src/features.py` (exact version: `git log -1 -- src/prepare_data.py`); `python -m src.prepare_data` rebuilds every file from the raw file |

Lineage, raw → published (from `reports/cleaning_log.csv`):

| Step | Rows after |
|---|---|
| All property ads | 203,874 |
| House and apartment rentals | 22,400 |
| Monthly rent stated in Rs | 21,918 |
| Exact duplicate ads removed | 20,994 |
| Reposted units removed (earliest kept) | 16,776 |
| Impossible values removed | 16,523 |
| Extreme rent/sqft removed (training cut-offs; 105 training ads removed, 52 test ads moved to `test_outliers.csv`) | **16,366** |

To verify a copy: `certutil -hashfile data\raw\properties.csv SHA256` (Windows) or
`sha256sum data/raw/properties.csv` must print the SHA-256 above.

Ad text, titles, addresses, user IDs and phone numbers are **not** included; only structured
fields and yes/no flags derived from the text are kept. The model's text component (TF-IDF +
Ridge) is trained locally from the raw Kaggle file; the ad text itself is never published.

**Price removal (target-leakage guard).** About 1 ad in 9 (1,897 of 16,366) states its own rent
in the text, e.g. "Rs. 75,000/=" or "1.5 lakhs per month". Before **any** text-derived value is
computed (the furnishing and amenity/keyword flags below, and the text model), every number and
every price word (Rs, LKR, rupees, lakh(s), k, million, thousand, price, rent is, per month,
monthly, /=, ...) is removed (`strip_prices` in `src/features.py`). The app and the API apply the
same function to a pasted description. Compared with the earlier extraction this changed 26 flag
values in the published file (e.g. "1ac" is now read as A/C once the number is removed).

## Size
- Raw property ads: 203,874 → house + apartment rentals: 22,400 → **final: 16,366 rows, 33 columns**
- Time-based split (column `split`): **train 10,740** ads (Sep 2022 – Jan 2023), **test 5,626** ads (Feb – Apr 2023)
- 12,285 houses, 4,081 apartments; 22 districts, 89 location groups; mostly Colombo (13,263) and Gampaha (1,716)

## Cleaning applied (rows removed)
| Step | Removed |
|---|---|
| Not a house/apartment rental | 181,474 |
| Rent not stated per month | 482 |
| Exact duplicate ads (same text) | 924 |
| Reposted units (same type, location, rooms, size, land, rent) | 4,218 |
| Impossible values (rent < Rs 5,000 or > Rs 3 M; rooms outside 1–10; size outside 150–20,000 sqft; land outside 1–400 perches) | 253 |
| Extreme rent per sqft (outside the 0.5%–99.5% range of **training** ads: Rs 4–647 per sqft): 105 training ads removed, 52 test ads moved to `test_outliers.csv` | 157 |

The 52 **test-month** ads removed by the rent-per-sqft filter are published separately in
`data/processed/test_outliers.csv` (same columns). They are not used for training or the main
test score; they let anyone check how much the filter flatters the test score
(`reports/sensitivity.csv`).

No size or land values were missing in the rental ads; median imputation (by property type and
bedrooms) is kept as a safeguard for new data. Apartments → land size set to 0 (not applicable).
Locations with < 15 **training** ads → "<district> - other".

**Leakage prevention:** every statistic learned from the data (outlier cut-offs, imputation
medians, which locations count as rare) is computed on the **training months only** and then
applied to all rows. Fixed domain rules (e.g. rent between Rs 5,000 and Rs 3,000,000) are applied
to all rows. Reposts are de-duplicated keeping the earliest post, so a unit first advertised in a
training month cannot reappear in the test months.

## Inflation adjustment
`rent_const_feb2023 = rent_lkr × CCPI(Feb 2023) / CCPI(month posted)`
`rent_est_nov2026  = rent_const_feb2023 × CCPI(Nov 2026) / CCPI(Feb 2023)`  (factor ×1.1166)

The DCS rebased the CCPI from 2013=100 to 2021=100 in February 2023. Months before January 2023
were published only on the old base, so they were **spliced** onto the new base using January
2023, which was published on both (244.3 old base = 188.6 new base; link factor 0.7720).
Check: the official November 2023 value (193.4) and its year-on-year inflation (3.4%) imply
November 2022 ≈ 187.0; the spliced value is 187.3 (0.15% difference).

## Columns
| Column | Type | Description | Example |
|---|---|---|---|
| row_id | int | Row identifier (also links to the ad-text file used for training, which is **not** published) | 7203 |
| posted | datetime | When the ad was posted, Asia/Colombo time (+05:30) | 2023-01-01 06:06:04+05:30 |
| posted_month | text | Year-month of posting | 2023-01 |
| split | text | `train` (before 1 Feb 2023) or `test` (from 1 Feb 2023) | train |
| property_type | text | House or Apartment | House |
| district | text | District | Colombo |
| location | text | Town/area (rare ones grouped) | Dehiwala |
| bedrooms | int | Number of bedrooms | 3 |
| bathrooms | int | Number of bathrooms | 2 |
| size_sqft | float | Floor area in sqft | 1500 |
| land_perches | float | Land size (0 for apartments) | 7 |
| furnishing | text | Furnished / Semi-furnished / Unfurnished / Not stated (from ad text) | Not stated |
| has_ac, has_parking, has_pool, has_gym, has_hot_water, has_garden | 0/1 | Amenity mentioned in the ad text, after numbers and prices are removed | has_parking = 1 |
| kw_luxury, kw_sea_view, kw_brand_new, kw_upstairs, kw_ground_floor, kw_servant_room, kw_office_use, kw_two_storey, kw_annex, kw_security, kw_lift | 0/1 | Keyword mentioned in the ad text, after numbers and prices are removed (patterns in `src/features.py`) | kw_two_storey = 1 |
| rent_lkr | float | **Advertised monthly rent (Rs)**, in the prices of the posting month | 77500 |
| ccpi_at_post | float | CCPI (2021=100) in the posting month | 188.6 |
| rent_const_feb2023 | float | **Target**: rent in February 2023 prices (77,500 × 189.5 / 188.6) | 77870 |
| rent_est_nov2026 | float | Indicative rent in November 2026 prices (× 1.1166) | 86951 |

The examples are one real row (`row_id` 7203: a 3-bedroom house in Dehiwala, January 2023).

## Known limitations
- **Asking** prices, not agreed rents.
- Ads cover only ~6 months (Sept 2022 – Apr 2023); long-term trends cannot be learned.
- The CCPI measures **all** consumer prices in urban Colombo, not rents specifically. Rents may
  have risen faster or slower, so `rent_est_nov2026` is an **estimate**, not an observed price.
- The CCPI "Housing, Water, Electricity, Gas and Other Fuels" group was **not** used because it is
  dominated by utility tariffs, which moved very differently from rents.
- Heavily weighted towards Colombo and Gampaha; other districts have few ads.
- November 2026 CCPI value (211.6) taken from a press report of the CBSL release; consistent with
  the CBSL's published monthly changes. It affects only `rent_est_nov2026`.
- Amenity and keyword flags come from pattern matching and can miss or misread some ads
  (e.g. "no parking" still sets `has_parking`).

## Intended use
Teaching and research; an indicative rent guide. Not an official valuation.
