# IFRS 9 PD Models Framework via Survival Approach

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![lifelines](https://img.shields.io/badge/lifelines-Survival%20Analysis-red?style=for-the-badge)
![DuckDB](https://img.shields.io/badge/DuckDB-Data%20Access-yellow?logo=duckdb&style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository implements a **survival-based Probability of Default (PD)** model aligned with IFRS 9 / TFRS 9 Expected Credit Loss (ECL) requirements. The model estimates a **monthly lifetime PD term structure** for each risk segment from the time between an observation date and the first default. Accounts that close early or are still performing at the end of the data are used for as long as they are observed.

## Overview
This project implements a **survival PD model** designed to support IFRS 9 ECL calculation. The time origin is the snapshot (observation) date, and `k` is the number of months after it. Default is 90+ DPD. Closure and prepayment are treated as censoring, because prepayment is handled in EAD.

The implementation emphasizes:
- Explicit formulas and published backtests, for auditability and model governance
- One curve per segment, so that segments can differ in the timing of default as well as its level
- A smooth curve that extends the observed data to 120 months

The resulting PD term structures are intended for Stage 1 (12-month PD) and Stage 2 (lifetime PD). The current version has a through-the-cycle (TTC) baseline and a forward-looking model. The lifetime PD with forward-looking information is not built yet.

<div align="center">

| Section | Notebook | Status |
|---|---|:---:|
| 0. Model Segmentation | `01_ttc_baseline` | Done |
| 1. TTC Baseline Model | `01_ttc_baseline` | Done |
| 2. Forward-looking Model | `02_fwl_model` | Done |
| 3. Lifetime Model | | Not started |

</div>

## Project Structure
```
pd_survival_model/
├── .devcontainer/
│   └── devcontainer.json                         #Codespaces / Dev Container setup
├── notebooks/
│   ├── 01_ttc_baseline.ipynb
│   └── 02_fwl_model.ipynb                        #MEV selection and Cox PH model
├── src/
│   ├── __init__.py
│   ├── data_io.py                                #R2 connection, load_data() and save_data()
│   ├── config.py                                 #Constants and thresholds
│   ├── segmentation.py                           #Segment rules, merge and merge analysis
│   ├── survival_data.py                          #Data checks and risk table
│   ├── km.py                                     #Weighted Kaplan-Meier
│   ├── tlge.py                                   #TL-GE survival function and fit
│   ├── pd_term.py                                #PD term structure
│   ├── backtest.py                               #Backtests
│   ├── mev.py                                    #MEV transformation and monthly target
│   ├── feature_selection.py                      #Univariate selection, clustering and combinations
│   ├── cox_model.py                              #Cox PH model, assumption tests and export
│   └── plot_function.py
├── data/
│   ├── raw/
│   │   └── mev_data.csv                          #24 macroeconomic variables
│   └── processed/
│       ├── h0_by_segment.parquet
│       ├── pd_term_structure.parquet
│       ├── tlge_params.csv
│       ├── ae_by_year_ttc.parquet
│       ├── backtest_summary.csv
│       ├── mev_transformed.parquet
│       └── mev_sign_transformed.parquet
├── images/                                       #Overview and figures exported from notebooks
│   ├── ttc_base_overview.jpg
│   ├── 01_km_vs_tlge.png
│   ├── 02_h0_by_segment.png
│   ├── 03_cum_pd_by_segment.png
│   ├── 04_curve_fit_band.png
│   ├── 05_ae_by_year.png
│   ├── 06_stability.png
│   ├── 07_fwl_univariate.png
│   ├── 08_fwl_cluster.png
│   └── 09_fwl_backtest.png
├── model/
│   └── fwl_model.pkl                             #27 candidate models and the selected one
├── CLAUDE.md                                     #Data storage guidelines
├── spec_nb01.md                                  #Build specification of 01_ttc_baseline
├── spec_nb02.md                                  #Build specification of 02_fwl_model
├── requirements.txt
└── README.md
```

## Data Storage
Row-level datasets are not stored in this repository. They are kept in the Cloudflare R2 bucket `ds-data` and read only through `src/data_io.py` (`get_connection()` and `load_data()`). Credentials are provided as Codespaces secrets (`R2_ACCOUNT_ID`, `R2_KEY_ID`, `R2_SECRET`).

<div align="center">

| R2 dataset | Description | Written by | Read by |
|---|---|:---:|:---:|
| `processed/cohort_train` | Development sample, one row per account and snapshot, with 12-month and lifetime default flags | `01_data_preparation` in [pd_cohort_model](https://github.com/naenumtou/pd_cohort_model) | `01_ttc_baseline` |

</div>

Small aggregated outputs are saved under `data/processed/` and tracked by git. This project writes nothing to R2.

<div align="center">

| File | Content |
|---|---|
| `h0_by_segment.parquet` | Conditional marginal PD per segment and month, the NB02 baseline |
| `pd_term_structure.parquet` | `sf`, `h0`, `marginal_pd` and `cum_pd` per segment and month |
| `tlge_params.csv` | TL-GE parameters, weighted MSE and bound status |
| `ae_by_year_ttc.parquet` | Actual, expected and A/E per segment and year |
| `backtest_summary.csv` | One row per segment per test |
| `mev_transformed.parquet` | 840 transformed MEV series per month, input of the lifetime model |
| `mev_sign_transformed.parquet` | Type, expected sign and source MEV per series |

</div>

## Project Details
### 0. Model Segmentation
The rules in `segment_assign()` give 12 original segments. Two of them are merged and the rest are renumbered by `SEGMENT_MAP` in `src/config.py`.

| Final segment | Original segment | Rule |
|---|---|---|
| `segment_0` - `segment_3` | `segment_0` - `segment_3` | `MOB <= 6`, `del` = 0, 1, 2, 3 |
| **`segment_4`** | **`segment_4` + `segment_5`** | `MOB > 6`, score band B1 or B2 |
| `segment_5` | `segment_6` | `MOB > 6`, B3 |
| `segment_6` | `segment_7` | `MOB > 6`, B4 |
| `segment_7` | `segment_8` | `MOB > 6`, B5 |
| `segment_8` | `segment_9` | `MOB > 6`, B6 |
| `segment_9` | `segment_10` | `MOB > 6`, B7 |
| `segment_10` | `segment_11` | `MOB > 6`, B8 |

> **Note:** the same name can mean different groups before and after the merge. Apply `segment_merge()` once only. All results and exports use final labels.

**Why B1 and B2 are merged**

| Measure | B1 (original 4) | B2 (original 5) | B1 + B2 (final 4) | B3 (original 6) |
|---|---|---|---|---|
| Rows | 75,277 | 127,956 | 203,233 | 72,018 |
| Accounts | 6,433 | 12,597 | 12,630 | 14,079 |
| Default rows | 257 | 1,867 | 2,124 | 2,287 |
| Accounts that default | **44** | 360 | 360 | 613 |
| Rows at risk, month 36 | 1,067 | 34,802 | 35,869 | 22,961 |
| Rows at risk, month 48 | **121** | 9,406 | 9,527 | 10,582 |
| Rows at risk, month 60 | **14** | 781 | 795 | 1,235 |
| 12-month unbias ODR | 0.09% | 0.32% | 0.24% | 0.75% |
| 12-month PD, TL-GE | 0.08% | 0.39% | 0.30% | 0.95% |
| 60-month PD, Kaplan-Meier | 4.18% | 3.51% | 3.35% | 6.46% |
| 60-month PD, TL-GE | 5.25% | 4.01% | 3.88% | 7.50% |
| 120-month PD, TL-GE | **17.83%** | 8.98% | 9.26% | 15.12% |

- B1 has the lowest 12-month ODR, but a separate curve gives it a higher 120-month PD than B2 and B3. This would break the rank order.
- The long end of B1 is not reliable: its defaults come from 44 accounts, and only 121 rows remain at risk at month 48.
- After the merge, the 120-month PD is 9.26%, below the 15.12% of B3, and the rank order holds.
- **Cost of the merge:** B1 and B2 share one PD, so B1 is overestimated at 12 months (0.30% against an ODR of 0.09%).

### 1. TTC Baseline Model
<p align="center">
<img alt="Overview of the TTC baseline: data, segments, Kaplan-Meier, TL-GE, PD term structure and backtests" src="images/ttc_base_overview.jpg" />
</p>

#### 1.1 Kaplan-Meier
For each segment, with $n(k)$ rows at risk and $d(k)$ defaults in month $k$:

```math
S_{KM}(k) = \prod_{j=1}^{k}\left(1 - \frac{d(j)}{n(j)}\right)
```

The curve uses every observed month, but it is uneven and stops at the last observed month (64 to 73, depending on the segment). TL-GE smooths it and extends it to 120 months.

#### 1.2 TL-GE Fitting
**The original form has three parameters:** $\alpha$, $\beta$ and $\lambda$.

```math
u(t) = 1 - e^{-\lambda t}, \qquad x(t) = u(t)^{\alpha}, \qquad F(t) = \left[x(t)\,(2 - x(t))\right]^{\beta}, \qquad S(t) = 1 - F(t)
```

**The problem.** On this data, the fit keeps improving as $\alpha$ falls towards 0 and $\beta$ rises towards infinity. The two parameters offset each other, so the optimiser always runs to the edge of its bounds. In the three-parameter fits, 11 of the 12 original segments ended at a bound, even after the bounds were widened 5 times. The result then depends on the chosen bounds and not only on the data.

**Combining the two parameters.**

**Step 1 — Rewrite the distribution function.** Because $x(2 - x) = 1 - (1 - x)^2$:

```math
\ln F(t) = \beta \, \ln\left[1 - \left(1 - x(t)\right)^2\right]
```

**Step 2 — Approximate for small $\alpha$.** Write $L(t) = \ln u(t)$, so that $x(t) = e^{\alpha L(t)}$:

```math
1 - x(t) = 1 - e^{\alpha L(t)} \approx -\alpha \, L(t)
```

**Step 3 — Approximate the logarithm.** Use $\ln(1 - z) \approx -z$ for small $z$, with $z = (1 - x)^2 \approx \alpha^2 L(t)^2$:

```math
\ln F(t) \approx -\beta \, \alpha^2 \, L(t)^2
```

**Step 4 — Take the limit.** Only the product $\beta \alpha^2$ is left. Hold $c = \beta \alpha^2$ fixed and let $\alpha \to 0$. The error terms are of order $c \, \alpha$ and vanish, which gives the exact limit:

```math
F(t) = \exp\left(-c \left[\ln\left(1 - e^{-\lambda t}\right)\right]^2\right), \qquad S(t) = 1 - F(t)
```

**Why this is still a valid survival curve**, for any $c > 0$ and $\lambda > 0$:

| Requirement | Reason |
|---|---|
| $S(0) = 1$ | At $t = 0$, $u = 0$ and $\ln u \to -\infty$, so $F(0) = 0$ |
| $S(\infty) = 0$ | As $t \to \infty$, $u \to 1$ and $\ln u \to 0$, so $F \to 1$ |
| $S$ never increases | $\ln u$ is negative and rises towards 0, so $(\ln u)^2$ falls and $F$ rises |
| $0 \le S \le 1$ | $F$ is the exponential of a number that is zero or negative |
| $0 \le h_0 \le 1$ | Follows from $S$ being non-increasing and within [0, 1] |

**Numerical check.** For `segment_7` ($c = 0.0955$, $\lambda = 0.00036$), keep $c$ fixed and reduce $\alpha$. The original equation converges to the combined one:

| $\alpha$ | $\beta = c / \alpha^2$ | $F(12)$ | $F(60)$ | $F(120)$ |
|---|---|---|---|---|
| 1 | 0.0955 | 63.51% | 73.94% | 78.83% |
| 0.1 | 9.546 | 15.69% | 35.84% | 48.23% |
| 0.01 | 954.6 | 6.81% | 25.67% | 39.61% |
| 0.001 | 95,460 | 5.98% | 24.50% | 38.59% |
| **Limit (used here)** | **Combined into $c$** | **5.89%** | **24.37%** | **38.47%** |

**What the combination does and does not claim.** The combined curve equals the original one only in the limit of small $\alpha$. It does not replace the three-parameter form for every possible $\alpha$, as the first row of the table shows. It is appropriate here because small $\alpha$ is where the data leads the fit. The weighted mean squared error was lower than or practically equal to the three-parameter fit in 11 of 12 original segments. The exception is B1, now merged, where the three-parameter error was lower (3.77e-7 against 4.63e-7).

| Original segment | Error, three parameters at a bound | Error, combined |
|---|---|---|
| `segment_1` | 4.99e-4 | 2.38e-4 |
| `segment_3` | 2.28e-4 | 0.66e-4 |
| `segment_9` | 1.50e-4 | 0.60e-4 |

**Fitting.** $c$ and $\lambda$ minimise the squared error against Kaplan-Meier, weighted by rows at risk:

```math
\min_{c,\,\lambda}\ \frac{\sum_k n(k)\,\left(S_{TLGE}(k) - S_{KM}(k)\right)^2}{\sum_k n(k)}
```

<p align="center">
<img alt="Kaplan-Meier and TL-GE survival curves for 11 segments" src="images/01_km_vs_tlge.png" />
<br><em>Kaplan-Meier (blue) and the fitted TL-GE curve (orange). The dotted line marks the last observed month; TL-GE is extrapolated beyond it. Each panel has its own vertical scale.</em>
</p>

```
[TL-GE parameters]
segment_0:   c: 0.0815     lam: 0.000120
segment_1:   c: 0.0773     lam: 0.000730
segment_2:   c: 0.0558     lam: 0.002336
segment_3:   c: 0.0121     lam: 0.002815
segment_4:   c: 0.1426     lam: 0.000141
segment_5:   c: 0.1163     lam: 0.000149
segment_6:   c: 0.1202     lam: 0.000295
segment_7:   c: 0.0955     lam: 0.000360
segment_8:   c: 0.0773     lam: 0.000482
segment_9:   c: 0.0430     lam: 0.000482
segment_10:  c: 0.0372     lam: 0.001047
```

#### 1.3 PD Term Structure
Everything is derived from $S(k)$, the probability of no default up to month $k$, with $S(0) = 1$.

**Cumulative PD:** the probability of default at any time from month 1 to month $k$. Default and survival are the only two outcomes, so

```math
PD_{cum}(k) = 1 - S(k)
```

**Unconditional marginal PD:** the probability of default in month $k$ exactly, seen from the observation date. It is the part of survival lost during the month:

```math
PD_{marg}(k) = S(k-1) - S(k) = PD_{cum}(k) - PD_{cum}(k-1)
```

**Conditional marginal PD (`h0`):** the probability of default in month $k$, given no default before month $k$. It divides the same loss by the accounts that are still alive:

```math
h_0(k) = \frac{S(k-1) - S(k)}{S(k-1)} = 1 - \frac{S(k)}{S(k-1)}
```

**How they connect**

```math
S(k) = \prod_{j=1}^{k}\left(1 - h_0(j)\right), \qquad PD_{marg}(k) = S(k-1)\,h_0(k), \qquad \sum_{j=1}^{k} PD_{marg}(j) = 1 - S(k) = PD_{cum}(k)
```

The last identity holds because the sum telescopes: $(S(0) - S(1)) + (S(1) - S(2)) + \dots + (S(k-1) - S(k)) = S(0) - S(k)$.

**Example: `segment_7`**

| `k` | `sf` $S(k)$ | `marginal_pd` | `h0` | `cum_pd` |
|---|---|---|---|---|
| 0 | 1.000000 | | | 0.000000 |
| 1 | 0.997527 | 1 - 0.997527 = 0.002473 | 0.002473 / 1 = 0.002473 | 0.002473 |
| 2 | 0.993255 | 0.997527 - 0.993255 = 0.004272 | 0.004272 / 0.997527 = 0.004282 | 0.006745 |
| 3 | 0.988376 | 0.993255 - 0.988376 = 0.004879 | 0.004879 / 0.993255 = 0.004912 | 0.011624 |

For a longer period, the same rules apply. With $S(12) = 0.941093$ and $S(24) = 0.884542$:

| Measure | Formula | Value |
|---|---|---|
| PD in year 1 | $1 - S(12)$ | 5.89% |
| PD in year 2, seen from today | $S(12) - S(24)$ | 5.66% |
| PD in year 2, given survival of year 1 | $(S(12) - S(24)) / S(12)$ | 6.01% |
| PD over two years | $1 - S(24)$ | 11.55% |

Use `marginal_pd` to weight the loss of each month in ECL. Use `h0` as the baseline for NB02, where the macroeconomic factors scale the conditional PD. Do not add up `h0` to obtain a cumulative PD.

<p align="center">
<img alt="Conditional marginal PD by month for 11 segments" src="images/02_h0_by_segment.png" />
<br><em>Conditional marginal PD <code>h0(k)</code> on a log scale: new accounts on the left, seasoned accounts on the right.</em>
</p>

<p align="center">
<img alt="Cumulative PD by month for 11 segments" src="images/03_cum_pd_by_segment.png" />
<br><em>Cumulative PD. Riskier segments have darker lines, and the lines do not cross within a group.</em>
</p>

#### 1.4 Model Back-testing
| # | Test | Green | Amber | Red |
|---|---|---|---|---|
| 1 | Curve fit: weighted R² against Kaplan-Meier | >= 95% | 90-95% | < 90% |
| 2 | 12-month PD against the 12-month unbias ODR | Report only | | |
| 3 | A/E through the cycle: bootstrap p-value | >= 0.05 | 0.01-0.05 | < 0.01 |
| 4 | Rank ordering of cumulative PD | Pass | | Fail |
| 5 | Parameter stability: largest relative change over rolling windows | <= 20% | 20-30% | > 30% |

**Bootstrap (test 3, and the band reported in test 1).** One account appears in many snapshots, so rows are not independent. The bootstrap draws accounts with replacement 1,000 times and takes every row of each drawn account.

##### Curve fit test (weighted R²)

The test measures how closely TL-GE follows Kaplan-Meier on the survival scale. Each month is weighted by its rows at risk $n(k)$, as in the fit:

```math
R^2 = 1 - \frac{\sum_k n(k)\,\left(S_{TLGE}(k) - S_{KM}(k)\right)^2}{\sum_k n(k)\,\left(S_{KM}(k) - \bar{S}_{KM}\right)^2}, \qquad \bar{S}_{KM} = \frac{\sum_k n(k)\,S_{KM}(k)}{\sum_k n(k)}
```

An R² of 100% means that the two curves are identical. An R² of 0% means that TL-GE is no better than a flat line at the mean.

The notebook also reports three measures that are not judged: the weighted RMSE, the largest gap, and the share of months inside the 95% bootstrap band of Kaplan-Meier (band coverage).

<p align="center">
<img alt="TL-GE curve against the 95% bootstrap band of Kaplan-Meier" src="images/04_curve_fit_band.png" />
<br><em>The 95% bootstrap band of Kaplan-Meier. Red crosses mark the months where TL-GE lies outside the band (report only).</em>
</p>

**The criterion was changed after the results were seen.** The original criterion was band coverage of at least 95%, and 10 of 11 segments failed it. The model itself was not changed.

- **Reason for the change:** the sample has more than 590,000 rows, so the band is very narrow and small gaps fall outside it. For example, `segment_5` fails on coverage with an RMSE of 0.15 percentage points. R² measures the size of the error, not its statistical significance.
- **Weakness of R²:** it is a more lenient test. Smooth decreasing curves tend to give a high R², and `segment_2` passes with a gap of 12.4 points at month 1. Read R² together with the largest gap and the coverage.

##### A/E test (actual over expected)

The test asks whether the model predicts the right **number** of defaults.

- **Actual:** the number of defaults observed in the data.
- **Expected:** the number of defaults the model predicts for the same accounts. For each month, multiply the rows at risk by the conditional PD, then add up all snapshots and months:

```math
Expected = \sum_{snapshot}\ \sum_{k} n_{at\ risk}(snapshot, k) \times h_0(k), \qquad A/E = \frac{Actual}{Expected}
```

| A/E | Meaning |
|---|---|
| = 1 | The model predicts the observed number of defaults |
| > 1 | More defaults than predicted: the model underestimates risk |
| < 1 | Fewer defaults than predicted: the model overestimates risk |

*Example:* if 1,000 rows are at risk and `h0` is 0.5%, the model expects 5 defaults. If 6 occur, A/E = 6 / 5 = 1.20.

**Is the difference from 1 more than chance?** A/E is recomputed on each bootstrap sample. The two-sided p-value is

```math
p = 2 \times \min\left\{\,share(A/E \le 1),\ share(A/E \ge 1)\right\}
```

A large p-value means that an A/E of 1 is consistent with the data. The traffic light uses the full period only.

**By calendar year.** A month $k$ belongs to the year of the snapshot date plus $k$ months. For `segment_7`:

| | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | Full period |
|---|---|---|---|---|---|---|---|---|
| Actual | 12 | 389 | 1,267 | 1,660 | 1,449 | 1,431 | 244 | 6,452 |
| Expected | 6 | 305 | 1,013 | 1,511 | 1,755 | 1,738 | 218 | 6,545 |
| A/E | 1.94 | 1.28 | 1.25 | 1.10 | 0.83 | 0.82 | 1.12 | 0.99 |

Yearly values are shown and not judged. A through-the-cycle PD is an average over good and bad years, so yearly A/E is expected to move around 1. NB02 is meant to explain this movement with macroeconomic factors.

<p align="center">
<img alt="Yearly actual over expected ratio for 11 segments" src="images/05_ae_by_year.png" />
<br><em>A/E per calendar year. The dashed line marks actual equal to expected. Each panel has its own vertical scale.</em>
</p>

**Limit of the test.** The model is fitted and tested on the same data. An A/E close to 1 over the full period confirms the average level, not the ability to predict future defaults.

##### Rank ordering test

The test works at **segment level**, on `cum_pd(k)` at **every month from 1 to 120**. Each segment is compared with the one before it, and its cumulative PD must be strictly higher. One failing month is enough to fail the segment.

Segments are compared within two groups, because the groups are ordered by different risk drivers:

- New accounts, by delinquency: `segment_0` < `segment_1` < `segment_2` < `segment_3`
- Seasoned accounts, by score band: `segment_4` < `segment_5` < ... < `segment_10`

The test does not compare the two groups with each other, and it does not measure ranking between individual accounts (such as AUC or Gini).

##### Parameter stability test

The model is refitted on rolling snapshot windows of 3 years, moving by 1 year: 2014-01 to 2016-12, 2015-01 to 2017-12, 2016-01 to 2018-12, and 2017-01 to 2019-02. The last window is shorter, so that every snapshot is used. The 12-month and the 120-month PD of each window are compared with the full-sample model:

```math
change = \frac{PD_{window}}{PD_{full}} - 1
```

The result uses the largest absolute change. The notebook plots both changes per window, with the green zone and the red limit.

<p align="center">
<img alt="Relative PD change by snapshot window for 11 segments" src="images/06_stability.png" />
<br><em>Change in 12-month and 120-month PD per snapshot window. The grey area is the green zone, and the dashed red lines are the red limit.</em>
</p>

#### 1.5 Results and Limitations
<div align="center">

<table>
  <thead>
    <tr>
      <th align="center" rowspan="2">Segment</th>
      <th align="center" colspan="3">PD</th>
      <th align="center" colspan="4">1. Curve fit</th>
      <th align="center" colspan="2">3. A/E through the cycle</th>
      <th align="center" rowspan="2">4. Rank ordering</th>
      <th align="center" rowspan="2">5. Stability<br>(largest change)</th>
    </tr>
    <tr>
      <th align="center">12m ODR</th>
      <th align="center">12m PD</th>
      <th align="center">120m PD</th>
      <th align="center">Weighted R²</th>
      <th align="center">RMSE</th>
      <th align="center">Largest gap</th>
      <th align="center">Band coverage</th>
      <th align="center">A/E</th>
      <th align="center">p-value</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center"><code>segment_0</code></td><td align="center">2.87%</td><td align="center">3.05%</td><td align="center">23.00%</td><td align="center">🟢 99.34%</td><td align="center">0.30%</td><td align="center">1.47% at k = 69</td><td align="center">71.23%</td><td align="center">0.9918</td><td align="center">🟢 0.6640</td><td align="center">Pass</td><td align="center">🔴 38.09%</td></tr>
    <tr><td align="center"><code>segment_1</code></td><td align="center">17.29%</td><td align="center">17.58%</td><td align="center">62.20%</td><td align="center">🟢 98.52%</td><td align="center">1.54%</td><td align="center">6.63% at k = 72</td><td align="center">41.67%</td><td align="center">0.9757</td><td align="center">🟢 0.2820</td><td align="center">Pass</td><td align="center">🟢 17.87%</td></tr>
    <tr><td align="center"><code>segment_2</code></td><td align="center">46.51%</td><td align="center">48.72%</td><td align="center">89.51%</td><td align="center">🟢 95.77%</td><td align="center">4.09%</td><td align="center">12.40% at k = 1</td><td align="center">39.13%</td><td align="center">0.9450</td><td align="center">🟢 0.0660</td><td align="center">Pass</td><td align="center">🟢 4.94%</td></tr>
    <tr><td align="center"><code>segment_3</code></td><td align="center">86.60%</td><td align="center">86.96%</td><td align="center">98.14%</td><td align="center">🟢 99.34%</td><td align="center">0.81%</td><td align="center">2.95% at k = 66</td><td align="center">78.79%</td><td align="center">0.9897</td><td align="center">🟢 0.7140</td><td align="center">Pass</td><td align="center">🟢 1.71%</td></tr>
    <tr><td align="center"><code>segment_4</code></td><td align="center">0.24%</td><td align="center">0.30%</td><td align="center">9.26%</td><td align="center">🟢 99.67%</td><td align="center">0.04%</td><td align="center">0.56% at k = 63</td><td align="center">84.85%</td><td align="center">0.9940</td><td align="center">🟢 0.9460</td><td align="center">Pass</td><td align="center">🔴 45.08%</td></tr>
    <tr><td align="center"><code>segment_5</code></td><td align="center">0.75%</td><td align="center">0.95%</td><td align="center">15.12%</td><td align="center">🟢 99.24%</td><td align="center">0.15%</td><td align="center">1.45% at k = 63</td><td align="center">74.24%</td><td align="center">0.9825</td><td align="center">🟢 0.7060</td><td align="center">Pass</td><td align="center">🟡 21.54%</td></tr>
    <tr><td align="center"><code>segment_6</code></td><td align="center">1.86%</td><td align="center">2.16%</td><td align="center">25.73%</td><td align="center">🟢 99.53%</td><td align="center">0.19%</td><td align="center">2.94% at k = 63</td><td align="center">81.82%</td><td align="center">0.9942</td><td align="center">🟢 0.9300</td><td align="center">Pass</td><td align="center">🔴 39.66%</td></tr>
    <tr><td align="center"><code>segment_7</code></td><td align="center">5.44%</td><td align="center">5.89%</td><td align="center">38.47%</td><td align="center">🟢 99.26%</td><td align="center">0.51%</td><td align="center">2.51% at k = 59</td><td align="center">75.76%</td><td align="center">0.9857</td><td align="center">🟢 0.6860</td><td align="center">Pass</td><td align="center">🟢 17.39%</td></tr>
    <tr><td align="center"><code>segment_8</code></td><td align="center">12.31%</td><td align="center">12.83%</td><td align="center">52.71%</td><td align="center">🟢 99.25%</td><td align="center">0.78%</td><td align="center">5.72% at k = 66</td><td align="center">75.76%</td><td align="center">0.9894</td><td align="center">🟢 0.7120</td><td align="center">Pass</td><td align="center">🟢 12.93%</td></tr>
    <tr><td align="center"><code>segment_9</code></td><td align="center">31.35%</td><td align="center">31.90%</td><td align="center">70.03%</td><td align="center">🟢 99.23%</td><td align="center">1.12%</td><td align="center">5.79% at k = 65</td><td align="center">73.85%</td><td align="center">0.9853</td><td align="center">🟢 0.5760</td><td align="center">Pass</td><td align="center">🟢 7.17%</td></tr>
    <tr><td align="center"><code>segment_10</code></td><td align="center">48.04%</td><td align="center">48.94%</td><td align="center">84.38%</td><td align="center">🟢 99.31%</td><td align="center">1.29%</td><td align="center">3.48% at k = 64</td><td align="center">98.44%</td><td align="center">0.9868</td><td align="center">🟢 0.7300</td><td align="center">Pass</td><td align="center">🟢 4.43%</td></tr>
  </tbody>
</table>

</div>

> Note: Test 2 (12-month check) is report-only and is covered by the 12m ODR and 12m PD columns. On a narrow screen, scroll the table sideways.

**Known limitations**

- **Curve fit is weak at both ends.** Every segment passes on weighted R², but 10 of 11 segments have a band coverage below 90%. TL-GE predicts some defaults in the first months, before accounts can reach 90+ DPD, and gives a higher cumulative PD than Kaplan-Meier in the last observed months for most segments.
- **`segment_2` has the weakest fit:** RMSE of 4.1 percentage points. At month 1, TL-GE gives a PD of 12.9% against 0.5% observed.
- **Stability is red for three segments** because their 12-month PD varies between snapshot windows. The change in the 120-month PD stays below 20% for every segment.
- **Long-term PD relies on extrapolation.** About half of the 120-month PD of `segment_4`, and 40-45% for `segment_5` and `segment_6`, falls after the last observed month.

### 2. Forward-looking Model
**Result:** 27 candidate models pass every test. `MODEL_256` (`FDI_C_LAG6M` and `EXP_LAG6M`) is selected by the model owner. The candidate models are exported to `model/fwl_model.pkl` as input of the lifetime model.

**Univariate selection:** each transformed MEV is fitted on its own to the monthly actual over expected defaults. It passes if it has the expected sign, a Benjamini-Hochberg q-value below 0.05, and passes the trend check.

**Trend check:** the MEV is fitted again together with a linear time trend, and must keep its sign and a p-value below 0.05. The time trend is used for this check only. The rule was added after the first results, where 406 of 840 series passed and 281 of them explained less than the time trend alone. With the rule, 111 series pass.

<p align="center">
<img alt="Univariate analysis of 840 MEV series" src="images/07_fwl_univariate.png" />
<br><em>One point per MEV series. Green series pass, orange series are significant with the expected sign but fail the trend check.</em>
</p>

**Clustering:** the 111 series form 10 clusters with `varclushi-opt`. The two lowest `RS_Ratio` and the two highest `explained` of each cluster are kept, which gives 31 MEVs.

<p align="center">
<img alt="MEV series of the 10 clusters" src="images/08_fwl_cluster.png" />
<br><em>Standardised MEVs per cluster. Colored lines are the selected MEVs.</em>
</p>

**Combinations:** all combinations of 1 to 3 MEVs with at most one per cluster and per source MEV give 3,098 models.

**Cox PH model:** every combination is fitted with a discrete-time Cox proportional hazards model on the cell table (segment, snapshot month and `k`), with the TTC baseline `h0` fixed:

```math
h(s, k, t) = 1 - \left(1 - h_0(s, k)\right)^{\exp\left(\beta_0 + \beta' x(t)\right)}
```

**Assumption tests:** all tests are run on all models, then the models that fail any of them are removed. `Remaining` counts the models that also pass every row above.

<div align="center">

| Criterion | Passes if | Passed | Remaining |
|:---:|:---:|:---:|:---:|
| Expected sign | As expected | 2,536 | 2,536 |
| HAC p-value | < 0.05 | 606 | 591 |
| VIF | < 5 | 2,911 | 591 |
| Proportional hazards over `k` | p-value > 0.05 | 614 | 154 |
| Proportional hazards over segments | p-value > 0.05 | 2,505 | 75 |
| Linearity | p-value > 0.05 | 3,015 | 75 |
| Breusch-Godfrey, 12 lags | p-value > 0.05 | 1,730 | 57 |
| Engle-Granger | p-value <= 0.10 | 2,380 | 43 |
| Leave one month out | Same sign and p-value < 0.05 | 225 | 27 |

</div>

The 27 remaining models are the candidate models.

**Out-of-time test (report only):** the candidate models were also fitted on the first 36, 48 and 60 months to predict the following months. This was planned as a criterion and dropped after the results were seen. `MODEL_256` was about equal to the TTC baseline in two windows (gains of about -2% and -2%) and better in one (36%). Only `COPD_MA9M_LAG12M` + `EXP_LAG6M` beat TTC in all three.

**Back-testing:** actual over expected defaults per year, on the same months as the fit. 2014 starts in May and 2020 has two months.

<div align="center">

| Year | TTC | `MODEL_256` |
|:---:|:---:|:---:|
| 2014 | 1.2533 | 1.1564 |
| 2015 | 1.1175 | 1.0123 |
| 2016 | 1.2003 | 1.0184 |
| 2017 | 1.0482 | 1.0490 |
| 2018 | 0.8160 | 0.9765 |
| 2019 | 0.8713 | 0.9192 |
| 2020 | 1.0886 | 1.2075 |

</div>

<p align="center">
<img alt="Back-testing of MODEL_256" src="images/09_fwl_backtest.png" />
<br><em>Actual against predicted monthly default rate of <code>MODEL_256</code>.</em>
</p>

### 3. Lifetime Model
> Note: Not developed yet.

## License
MIT · Built for learning purposes
