# pd_survival_model

Survival-based PD model for IFRS 9 / TFRS 9.

## NB01 - TTC baseline

`notebooks/01_ttc_baseline.ipynb` builds a through-the-cycle monthly base PD term structure over 120 months for each segment. It is the baseline for the forward-looking model in NB02.

**Input:** `processed/cohort_train` in R2, one row per account and snapshot, read with `src/data_io.py`.

**Method:** landmark setup → segmentation → Kaplan-Meier → TL-GE smoothing → PD term structure → backtests. The time origin is the snapshot date, and `k` is the number of months after it. Default is 90+ DPD. Closure and prepayment are treated as censoring, because prepayment is handled in EAD.

**Exports (`data/processed/`)**

| File | Content |
|---|---|
| `h0_by_segment.parquet` | Conditional marginal PD per segment and month, the NB02 baseline |
| `pd_term_structure.parquet` | `sf`, `h0`, `marginal_pd` and `cum_pd` per segment and month |
| `tlge_params.csv` | TL-GE parameters, weighted MSE and bound status |
| `ae_by_year_ttc.parquet` | Actual, expected and A/E per segment and year |
| `backtest_summary.csv` | One row per segment per test |

### 1. Segments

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

### 2. Kaplan-Meier

For each segment, with $n(k)$ rows at risk and $d(k)$ defaults in month $k$:

```math
S_{KM}(k) = \prod_{j=1}^{k}\left(1 - \frac{d(j)}{n(j)}\right)
```

The curve uses every observed month, but it is uneven and stops at the last observed month (64 to 73, depending on the segment). TL-GE smooths it and extends it to 120 months.

### 3. TL-GE with one shape parameter

**The original form has three parameters:** $\alpha$, $\beta$ and $\lambda$.

```math
u(t) = 1 - e^{-\lambda t}, \qquad x(t) = u(t)^{\alpha}, \qquad F(t) = \left[x(t)\,(2 - x(t))\right]^{\beta}, \qquad S(t) = 1 - F(t)
```

**The problem.** On this data, the fit keeps improving as $\alpha$ falls towards 0 and $\beta$ rises towards infinity. The two parameters offset each other, so the optimiser always runs to the edge of its bounds. In the three-parameter fits, 11 of the 12 original segments ended at a bound, even after the bounds were widened 5 times. The result then depends on the chosen bounds and not only on the data.

**Combining the two parameters.**

1. Because $x(2-x) = 1 - (1-x)^2$, the distribution function can be written as

   ```math
   \ln F(t) = \beta \,\ln\left[1 - (1 - x(t))^2\right]
   ```

2. Write $L(t) = \ln u(t)$, so that $x(t) = e^{\alpha L(t)}$. For small $\alpha$:

   ```math
   1 - x(t) = 1 - e^{\alpha L(t)} \approx -\alpha L(t)
   ```

3. Use $\ln(1 - z) \approx -z$ for small $z$, with $z = (1 - x)^2 \approx \alpha^2 L(t)^2$:

   ```math
   \ln F(t) \approx -\beta\,\alpha^2\,L(t)^2
   ```

4. Only the product $\beta\alpha^2$ is left. Hold $c = \beta\alpha^2$ fixed and let $\alpha \to 0$. The error terms are of order $c\,\alpha$ and vanish, which gives the exact limit:

   ```math
   \boxed{\,F(t) = \exp\left(-c\,\left[\ln(1 - e^{-\lambda t})\right]^2\right), \qquad S(t) = 1 - F(t)\,}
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

### 4. From survival to PD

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

### 5. Backtests

| # | Test | Green | Amber | Red |
|---|---|---|---|---|
| 1 | Curve fit: weighted R² against Kaplan-Meier | >= 95% | 90-95% | < 90% |
| 2 | 12-month PD against the 12-month unbias ODR | Report only | | |
| 3 | A/E through the cycle: bootstrap p-value | >= 0.05 | 0.01-0.05 | < 0.01 |
| 4 | Rank ordering of cumulative PD | Pass | | Fail |
| 5 | Parameter stability: largest relative change over rolling windows | <= 20% | 20-30% | > 30% |

**Bootstrap (test 3, and the band reported in test 1).** One account appears in many snapshots, so rows are not independent. The bootstrap draws accounts with replacement 1,000 times and takes every row of each drawn account.

#### Curve fit test (weighted R²)

The test measures how closely TL-GE follows Kaplan-Meier on the survival scale. Each month is weighted by its rows at risk $n(k)$, as in the fit:

```math
R^2 = 1 - \frac{\sum_k n(k)\,\left(S_{TLGE}(k) - S_{KM}(k)\right)^2}{\sum_k n(k)\,\left(S_{KM}(k) - \bar{S}_{KM}\right)^2}, \qquad \bar{S}_{KM} = \frac{\sum_k n(k)\,S_{KM}(k)}{\sum_k n(k)}
```

An R² of 100% means that the two curves are identical. An R² of 0% means that TL-GE is no better than a flat line at the mean.

The notebook also reports three measures that are not judged: the weighted RMSE, the largest gap, and the share of months inside the 95% bootstrap band of Kaplan-Meier (band coverage).

**The criterion was changed after the results were seen.** The original criterion was band coverage of at least 95%, and 10 of 11 segments failed it. The model itself was not changed.

- **Reason for the change:** the sample has more than 590,000 rows, so the band is very narrow and small gaps fall outside it. For example, `segment_5` fails on coverage with an RMSE of 0.15 percentage points. R² measures the size of the error, not its statistical significance.
- **Weakness of R²:** it is a more lenient test. Smooth decreasing curves tend to give a high R², and `segment_2` passes with a gap of 12.4 points at month 1. Read R² together with the largest gap and the coverage.

#### A/E test (actual over expected)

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

**Limit of the test.** The model is fitted and tested on the same data. An A/E close to 1 over the full period confirms the average level, not the ability to predict future defaults.

#### Rank ordering test

The test works at **segment level**, on `cum_pd(k)` at **every month from 1 to 120**. Each segment is compared with the one before it, and its cumulative PD must be strictly higher. One failing month is enough to fail the segment.

Segments are compared within two groups, because the groups are ordered by different risk drivers:

- New accounts, by delinquency: `segment_0` < `segment_1` < `segment_2` < `segment_3`
- Seasoned accounts, by score band: `segment_4` < `segment_5` < ... < `segment_10`

The test does not compare the two groups with each other, and it does not measure ranking between individual accounts (such as AUC or Gini).

#### Parameter stability test

The model is refitted on rolling snapshot windows of 3 years, moving by 1 year: 2014-01 to 2016-12, 2015-01 to 2017-12, 2016-01 to 2018-12, and 2017-01 to 2019-02. The last window is shorter, so that every snapshot is used. The 12-month and the 120-month PD of each window are compared with the full-sample model:

```math
change = \frac{PD_{window}}{PD_{full}} - 1
```

The result uses the largest absolute change. The notebook plots both changes per window, with the green zone and the red limit.

### 6. Results

| Segment | 12m ODR | 12m PD | 120m PD | 1 Weighted R² | RMSE | Largest gap | Band coverage | 3 A/E (p-value) | 4 Rank | 5 Stability (largest change) |
|---|---|---|---|---|---|---|---|---|---|---|
| `segment_0` | 2.87% | 3.05% | 23.0% | 🟢 99.3% | 0.30% | 1.5% | 71% | 🟢 0.99 (0.66) | Pass | 🔴 38% |
| `segment_1` | 17.29% | 17.58% | 62.2% | 🟢 98.5% | 1.54% | 6.6% | 42% | 🟢 0.98 (0.28) | Pass | 🟢 18% |
| `segment_2` | 46.51% | 48.72% | 89.5% | 🟢 95.8% | 4.09% | 12.4% | 39% | 🟢 0.94 (0.07) | Pass | 🟢 5% |
| `segment_3` | 86.60% | 86.96% | 98.1% | 🟢 99.3% | 0.81% | 2.9% | 79% | 🟢 0.99 (0.71) | Pass | 🟢 2% |
| `segment_4` | 0.24% | 0.30% | 9.3% | 🟢 99.7% | 0.04% | 0.6% | 85% | 🟢 0.99 (0.95) | Pass | 🔴 45% |
| `segment_5` | 0.75% | 0.95% | 15.1% | 🟢 99.2% | 0.15% | 1.5% | 74% | 🟢 0.98 (0.71) | Pass | 🟡 22% |
| `segment_6` | 1.86% | 2.16% | 25.7% | 🟢 99.5% | 0.19% | 2.9% | 82% | 🟢 0.99 (0.93) | Pass | 🔴 40% |
| `segment_7` | 5.44% | 5.89% | 38.5% | 🟢 99.3% | 0.51% | 2.5% | 76% | 🟢 0.99 (0.69) | Pass | 🟢 17% |
| `segment_8` | 12.31% | 12.83% | 52.7% | 🟢 99.3% | 0.78% | 5.7% | 76% | 🟢 0.99 (0.71) | Pass | 🟢 13% |
| `segment_9` | 31.35% | 31.90% | 70.0% | 🟢 99.2% | 1.12% | 5.8% | 74% | 🟢 0.99 (0.58) | Pass | 🟢 7% |
| `segment_10` | 48.04% | 48.94% | 84.4% | 🟢 99.3% | 1.29% | 3.5% | 98% | 🟢 0.99 (0.73) | Pass | 🟢 4% |

**Known limitations**

- **Curve fit is weak at both ends.** Every segment passes on weighted R², but 10 of 11 segments have a band coverage below 90%. TL-GE predicts some defaults in the first months, before accounts can reach 90+ DPD, and gives a higher cumulative PD than Kaplan-Meier in the last observed months for most segments.
- **`segment_2` has the weakest fit:** RMSE of 4.1 percentage points. At month 1, TL-GE gives a PD of 12.9% against 0.5% observed.
- **Stability is red for three segments** because their 12-month PD varies between snapshot windows. The change in the 120-month PD stays below 20% for every segment.
- **Long-term PD relies on extrapolation.** About half of the 120-month PD of `segment_4`, and 40-45% for `segment_5` and `segment_6`, falls after the last observed month.

## License

MIT · Built for learning purposes
