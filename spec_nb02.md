# Build Spec — NB02 Forward-looking Model (`pd_survival_model`)

> **Status (2027-01-02):** done. `notebooks/02_fwl_model.ipynb` ends with 27 candidate models that pass every Cox PH criterion. LengYi selected `MODEL_261` (`FDI_C_LAG6M` + `LAB_LAG3M`), replacing `MODEL_256` because `EXP_LAG6M` is far outside its modelling range in 2025. The next step is the lifetime model.

## 1. How to work

1. Read this spec, `spec_nb01.md` and `CLAUDE.md` before doing anything.
2. Do only what LengYi asks for. Do not write code, install packages, commit or push without being told.
3. Follow the code style in `spec_nb01.md`, Section 10. No toy examples in notebooks.
4. Do not change the NB01 model or its exports.
5. Do not change a selection criterion after seeing its result without saying so in the notebook and the README.

## 2. Where to continue

1. Build the lifetime model with `model/fwl_model.pkl`, `h0_by_segment.parquet` and `mev_transformed.parquet`.
2. Use `predict_multiplier()` in `src/cox_model.py` for the multiplier per month. The MEVs must not be standardised before, the file holds the mean and standard deviation.
3. The forward-looking conditional PD is `1 - (1 - h0) ** multiplier`. Use the calendar month of each `k`.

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
| 2. Univariate | One MEV at a time | Expected sign, Benjamini-Hochberg q-value < 0.05 and trend check, see below | Done: 111 (406 before the trend check) |
| 3. Cluster | **`varclushi-opt`**, see below | Best 2 per cluster and rule | Done: 10 clusters, 31 MEVs |
| 4. Combine | `get_combinations()`, same rules as `pd_cohort_model`: 1–3 MEVs, at most one per cluster and per source MEV | All allowed combinations | Done: 3,098 (31 / 394 / 2,673) |
| 5. Fit and test | `run_cox_models()`, Cox PH model of Section 6 on the cell table. Every combination is tested, none is dropped | All 3,098 | Done |
| 6. Assumptions | `assumption_mask()`, see below | Counts per criterion | Done |
| 7. Candidates | `select_models()` | Models that pass every criterion | Done: 27 |
| 8. Select and export | `model_objects()` to `model/fwl_model.pkl` | 27 models, selected `MODEL_261` | Done |
| 9. Back-testing | `backtest_model()`, `plot_backtest()` | Report only | Done |
| Out-of-time | `out_of_time_test()`, not in the notebook. Three windows after 36, 48 and 60 training months | Report only. Dropped as a criterion by LengYi after seeing that 1 of 27 passed (`COPD_MA9M_LAG12M` + `EXP_LAG6M`). `MODEL_261`: gains of -10%, 33% and 11% | Done |

**Step 2 trend check:** each MEV is refitted together with a linear time trend and must keep its sign and a HAC p-value < 0.05. The time trend is not used in later steps. Added on 2027-01-02 after seeing that 406 of 840 series passed, 281 of them explaining less than the time trend alone. LengYi rejected three other filters: dropping `_LN`, one lag per series, and a stricter q-value.

**Step 3 with `varclushi-opt`:** use `VarClusHi_Opt(data, maxeigval2 = 1, maxclus = None)`, as in `multivariate_selection()` of `pd_cohort_model`. Keep the top 2 per cluster by lowest `RS_Ratio` and the top 2 by highest `explained` (which replaces R²). A MEV is kept if it meets either rule.

**Not used:** the time-shift test of chance results, rejected by LengYi. The R² > 50% rule of `pd_cohort_model`, because monthly defaults are much noisier than a 12-month ODR.

**Steps 5–7, Cox PH criteria:** expected sign, HAC p-value < 0.05, VIF < 5, proportional hazards over `k` and over segments (> 0.05), linearity (> 0.05), Breusch-Godfrey with 12 lags (> 0.05), Engle-Granger (<= 0.10), and the same sign with p-value < 0.05 when any single month is left out. Non-informative censoring is not tested (LengYi's decision). Limits are in `COX_THRESHOLD`.

- The proportional hazards and linearity p-values use a wild bootstrap in blocks of 6 months. In a simulation with the real residuals, chi-square p-values rejected true models between 0% and 47% of the time instead of 5%, depending on the variance used.
- The segment test has 10 degrees of freedom on 12 blocks, so it can miss real differences. Check A/E per segment for the final model.

### Results with the earlier `scipy` clustering (for reference only)

54 clusters, 90 MEVs, 94,026 combinations, 8,417 passed the fit and 3,083 passed the out-of-time test. Of these, 176 beat TTC in all three test windows.

| Combination | Total gain | 2017–18 | 2018–19 | 2019–20 |
|---|---|---|---|---|
| `HHD_C_LAG9M`, `IMP_LN_LAG3M`, `GOVE_C_LAG6M` | 28% | 16% | 53% | 3% |
| `COPD_MA12M_LAG12M`, `EXP_LAG6M`, `PII_MA3M_LAG9M` | 28% | 27% | 30% | 22% |
| `COPD_MA9M_LAG12M`, `PII_MA3M_LAG3M`, `GOVE_MA3M_LAG9M` | 30% | 28% | 48% | -10% |

Gain = reduction in Poisson deviance against the TTC baseline.

### Known limits

- MEVs and defaults both move slowly over this period. The trend check removes `BROMO`, `WAGE`, `PIR`, `HHD`, `BROLP`, `CCI` and `UNEM` completely, which does not prove that they are irrelevant: a pure trend cannot be separated from time over 70 months.
- Some MEVs pass the trend check but are almost a trend themselves (`GDP_MA12M`, levels of `MLR`; correlation with time of 0.98 or more). Review them if they reach the final combination.
- The out-of-time gain is optimistic: Steps 2–7 use all months, including the test months.
- Each month has only about 40–70 distinct defaulting accounts (18 in 2018-02), so monthly A/E is noisy.
- Linear interpolation of quarterly MEVs uses the next quarter's value.

## 6. Forward-looking model

Discrete-time Cox proportional hazards on the cell table, with `h0` fixed as offset:

```
h(segment, k, t) = 1 - (1 - h0(segment, k)) ** exp(b0 + b * x(t))
```

- Binomial likelihood with complementary log-log link and offset `ln(-ln(1 - h0))`, fitted by `run_cox_models()`. Checked against `statsmodels`.
- One set of coefficients for all segments.
- Newey-West standard errors over calendar months (6 lags), which also allow for correlation within a month.
- Compare A/E per year with `ae_by_year_ttc.parquet`, before and after the MEVs.
- Check that the coefficients do not depend on the first months of `k`, where TL-GE fits poorly (`segment_2` at `k = 1`).

## 7. Open decisions for LengYi

1. Are macroeconomic scenarios (base, upside, downside) available? `mev_data.csv` appears to hold historical values only.

## 8. Files

| File | Status |
|---|---|
| `notebooks/02_fwl_model.ipynb` | New |
| `src/mev.py`, `src/feature_selection.py` | New |
| `data/raw/mev_data.csv` | New |
| `src/config.py`, `src/plot_function.py` | Extended |
| `src/cox_model.py`, `model/fwl_model.pkl` | New |
| `data/processed/mev_transformed.parquet`, `data/processed/mev_sign_transformed.parquet` | New |
| `requirements.txt` | `varclushi-opt` and `joblib` added |
| `spec_nb02.md` | New |
