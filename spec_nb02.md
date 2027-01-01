# Build Spec — NB02 Forward-looking Model (`pd_survival_model`)

> **Status (2027-01-01):** work in progress. Steps 1–5 of the MEV selection are built and run in `notebooks/02_mev_feature_selection.ipynb`. Clustering must still be moved to `varclushi-opt` (Section 5, Step 3), so every count after Step 2 will change. The forward-looking model itself is not started.

## 1. How to work

1. Read this spec, `spec_nb01.md` and `CLAUDE.md` before doing anything.
2. Do only what LengYi asks for. Do not write code, install packages, commit or push without being told.
3. Follow the code style in `spec_nb01.md`, Section 10. No toy examples in notebooks.
4. Do not change the NB01 model or its exports.
5. Do not change a selection criterion after seeing its result without saying so in the notebook and the README.

## 2. Where to continue

1. Replace the `scipy` clustering in `cluster_selection()` with `varclushi-opt` and rerun the notebook.
2. LengYi answers the open decisions in Section 7.
3. Filter the candidates with the business rules and choose the final MEV combination.
4. Build the forward-looking model (Section 6).
5. Update `README.md`, Section 2.

## 3. Inputs

| Input | Gives | Location |
|---|---|---|
| `h0_by_segment.parquet`, `pd_term_structure.parquet` | TTC conditional 1-month PD per segment and `k` | `data/processed/` |
| `processed/cohort_train` | Rows at risk and defaults | R2, read only |
| `mev_data.csv` | 24 MEVs, 1993-03 to 2025-05 | `data/raw/`, copied from `pd_cohort_model` |

- Segments: apply `segment_assign()` and then `segment_merge()` once, to match the labels in `h0_by_segment.parquet`.
- Join `h0` on `segment` and `k`. Join MEVs on the calendar month (snapshot month + `k`).
- `GDP`, `FDI` and `HHD` are quarterly.

## 4. Target

The cell table (segment × snapshot × `k`, 24,350 rows) is summed to calendar months: `actual`, `expected = sum(n_at_risk * h0)` and `ae = actual / expected`. Months before the first default are removed, which leaves 70 months (2014-05 to 2020-02).

The selection uses this monthly table, because all cells of a month share the same MEV values:

```
actual(t) ~ Poisson(expected(t) * exp(b0 + b * x(t)))
```

`h0` stays fixed. P-values use Newey-West (HAC) standard errors with 6 lags over months.

## 5. MEV transformation and feature selection

| Step | Method | Keeps | Status |
|---|---|---|---|
| 1. Transform | Same as `mev_transformation()` in `pd_cohort_model`: interpolation, `_C`, `_LN`, `_MA` (3, 6, 9, 12), then `_LAG` (3, 6, 9, 12). Standardised over the modelling months | 840 series | Done, identical to the original output |
| 2. Univariate | One MEV at a time | Expected sign and Benjamini-Hochberg q-value < 0.05 | Done: 406 |
| 3. Cluster | **`varclushi-opt`**, see below | Best 2 per cluster | **To do** |
| 4. Combine | All combinations of 1–3 MEVs, at most one per cluster and per source MEV | Expected signs, p-value < 0.05, VIF < 5 | Built, rerun after Step 3 |
| 5. Out-of-time | Expanding window: 36 training months, then 12-month test windows (3 folds) | Lower deviance than TTC in total, no sign change | Built, rerun after Step 3 |
| 6. Final choice | LengYi chooses, with economic reasoning | One combination | To do |

**Step 3 with `varclushi-opt`:** use `VarClusHi_Opt(data, maxeigval2 = 1, maxclus = None)`, as in `multivariate_selection()` of `pd_cohort_model`. Keep the top 2 per cluster by lowest `RS_Ratio` and the top 2 by highest `explained` (which replaces R²). A MEV is kept if it meets either rule.

**Not used:** the time-shift test of chance results, rejected by LengYi. The R² > 50% rule of `pd_cohort_model`, because monthly defaults are much noisier than a 12-month ODR.

### Results with the earlier `scipy` clustering (for reference only)

54 clusters, 90 MEVs, 94,026 combinations, 8,417 passed Step 4 and 3,083 passed Step 5. Of these, 176 beat TTC in all three test windows.

| Combination | Total gain | 2017–18 | 2018–19 | 2019–20 |
|---|---|---|---|---|
| `HHD_C_LAG9M`, `IMP_LN_LAG3M`, `GOVE_C_LAG6M` | 28% | 16% | 53% | 3% |
| `COPD_MA12M_LAG12M`, `EXP_LAG6M`, `PII_MA3M_LAG9M` | 28% | 27% | 30% | 22% |
| `COPD_MA9M_LAG12M`, `PII_MA3M_LAG3M`, `GOVE_MA3M_LAG9M` | 30% | 28% | 48% | -10% |

Gain = reduction in Poisson deviance against the TTC baseline.

### Known limits

- Almost half of the series pass Step 2, because MEVs and defaults both move slowly over this period. Statistics alone cannot separate the candidates.
- The out-of-time gain is optimistic: Steps 2–4 use all months, including the test months.
- Each month has only about 40–70 distinct defaulting accounts (18 in 2018-02), so monthly A/E is noisy.
- Linear interpolation of quarterly MEVs uses the next quarter's value.

## 6. Forward-looking model (proposed, not confirmed)

Discrete-time Cox proportional hazards on the cell table, with `h0` fixed as offset:

```
h(segment, k, t) = 1 - (1 - h0(segment, k)) ** exp(b0 + b * x(t))
```

- Binomial GLM with complementary log-log link in `statsmodels`, offset `ln(-ln(1 - h0))`.
- One set of coefficients for all segments.
- Standard errors clustered by calendar month.
- Compare A/E per year with `ae_by_year_ttc.parquet`, before and after the MEVs.
- Check that the coefficients do not depend on the first months of `k`, where TL-GE fits poorly (`segment_2` at `k = 1`).

## 7. Open decisions for LengYi

1. Should a candidate have to beat TTC in **all three** test windows? Recommended.
2. Which MEVs must be used, and which do not suit a retail used-car portfolio (for example corporate debt)?
3. Is the model in Section 6 accepted, with one set of coefficients for all segments?
4. Are macroeconomic scenarios (base, upside, downside) available? `mev_data.csv` appears to hold historical values only.

## 8. Files

| File | Status |
|---|---|
| `notebooks/02_mev_feature_selection.ipynb` | New |
| `src/mev.py`, `src/feature_selection.py` | New |
| `data/raw/mev_data.csv` | New |
| `src/config.py`, `src/plot_function.py` | Extended |
| `requirements.txt` | `varclushi-opt` added |
| `spec_nb02.md` | New |
