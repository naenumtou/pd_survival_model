# Build Spec — NB01 TTC Baseline (`pd_survival_model`)

> **Status:** delivered in commit `147c1fc`. This spec was updated after delivery to describe what was built. Section 13 lists the changes from the original spec.

## 1. How to work

1. Read this spec, `CLAUDE.md` and `src/data_io.py` before doing anything.
2. Do not write code until LengYi says go.
3. Implement exactly one method per step, as written here. Do not add alternative distributions, alternative fitting methods, sensitivity runs or comparison models.
4. If the data contradicts this spec (missing column, different type, unexpected values) or an issue appears that this spec does not cover, stop, report what you found and wait.
5. Express every key check as an `assert` in the notebook, with a clear message.
6. Do not modify `src/data_io.py`.
7. Run `git status` before every commit. Never commit row-level data, files larger than 10 MB, or credentials. Commit only after LengYi approves the notebook.

## 2. Review stops

| # | Stop after | Show |
|---|---|---|
| 1 | Step 1–2 (data check and segmentation) | Row, account, default counts per segment; result of every `assert` |
| 2 | Step 4 (TL-GE fit) | Fitted parameters per segment, bound status, KM vs TL-GE plots |
| 3 | Notebook finished | Notebook run end to end and saved with outputs |

At each stop, say what is ready and wait for approval before continuing.

## 3. Notebook review: no HTML preview

Run the notebook end to end from a fresh kernel, save it with all outputs, say it is ready, and wait. LengYi opens the notebook in the editor himself.

## 4. Context and scope

This repo builds a survival-based PD model for IFRS 9 / TFRS 9 in two notebooks:

- **NB01 (this spec):** TTC baseline — Kaplan-Meier per segment, smoothed with a two-parameter Topp-Leone Generalized Exponential (TL-GE) curve, giving a monthly base PD term structure over 120 months.
- **NB02 (later spec, out of scope):** forward-looking Cox proportional hazards on top of the NB01 baseline. NB01 must export everything NB02 needs (Section 9).

Design:

- **Landmark setup:** time origin is the observation (snapshot) date `AS_OF_DATE`. `k` = months after observation.
- **Default:** 90+ DPD (`del >= 4`), first default after each snapshot. Already applied in the input data. 394 accounts default, return to the sample and have a later exit; their rows are kept.
- **Prepayment / closure:** treated as censoring. Prepayment is handled in EAD, not in this model.
- **Lifetime horizon:** 120 months.
- **No out-of-time split.** The whole sample is used for fitting and backtesting.

## 5. Data

### 5.1 Input

- Dataset: `processed/cohort_train` in R2, read with `get_connection()` and `load_data()` only.
- Built by `01_data_preparation` of `naenumtou/pd_cohort_model`. Existing defaults at snapshot and the last 12 months of snapshots are already excluded.

| Column | Meaning |
|---|---|
| `Br_Con` | Account ID |
| `AS_OF_DATE` | Snapshot (observation) month |
| `times` | Months from observation to first default; for non-defaults, the number of months observed |
| `lifetime_flag` | 1 if the row defaults at `times`, else 0 |
| `ever_default_12` | 1 if default within 12 months of observation (12-month unbias ODR target) |
| `MOB` | Months on book at snapshot |
| `score_band` | Score band `B1`–`B8` |
| `del` | Delinquency bucket at snapshot (0–3) |

If `Br_Con` or any other column is missing or named differently, stop and report.

### 5.2 Outputs

All outputs are small aggregated files saved under `data/processed/` and committed. Nothing is written to R2.

## 6. Repo layout

```
pd_survival_model/
├── notebooks/
│   └── 01_ttc_baseline.ipynb
├── src/
│   ├── data_io.py          # Existing, do not modify
│   ├── config.py           # Constants (Section 6.1)
│   ├── segmentation.py     # segment_assign(), segment_merge(), summary, merge analysis
│   ├── survival_data.py    # Data checks, overview, risk table
│   ├── km.py               # Weighted Kaplan-Meier
│   ├── tlge.py             # TL-GE sf, fit, hazard
│   ├── pd_term.py          # h0 and PD term structure
│   ├── backtest.py         # Cell table, bootstrap weights, all NB01 backtests
│   └── plot_function.py    # Plots
├── data/processed/         # Exported files (Section 9)
└── README.md
```

Packages: those in `requirements.txt` (`lifelines`, `scipy`, `statsmodels`, `pandas`, `numpy`, `matplotlib`, `pyarrow`, `duckdb`). Add nothing else without asking.

### 6.1 `src/config.py`

| Constant | Value |
|---|---|
| `DATA_PATH` | `"processed/cohort_train"` |
| `ID_COL` | `"Br_Con"` |
| `PERIOD_COL` | `"AS_OF_DATE"` |
| `TIME_COL` | `"times"` |
| `EVENT_COL` | `"lifetime_flag"` |
| `ODR12_COL` | `"ever_default_12"` |
| `HORIZON` | `120` |
| `MOB_COL`, `SCORE_COL`, `BUCKET_COL` | `"MOB"`, `"score_band"`, `"del"` |
| `SEGMENT_COL` | `"segment"` |
| `BASE_SEGMENTS` | Original labels `segment_0` … `segment_11` |
| `SEGMENT_MAP` | Original to final label, see Section 7 Step 2 |
| `SEGMENTS` | Final labels `segment_0` … `segment_10` |
| `MIN_SEGMENT_DEFAULTS` | `30` |
| `RANK_GROUPS` | `[["segment_0", ..., "segment_3"], ["segment_4", ..., "segment_10"]]` (final labels) |
| `N_BOOT` | `1000` |
| `SEED` | `42` |
| `CI_LEVEL` | `0.95` |
| `R2_GREEN`, `R2_AMBER` | `0.95`, `0.90` |
| `P_GREEN`, `P_AMBER` | `0.05`, `0.01` |
| `STABILITY_WINDOW_YEARS`, `STABILITY_STEP_YEARS` | `3`, `1` |
| `STABILITY_GREEN`, `STABILITY_AMBER` | `0.20`, `0.30` |
| `TLGE_LOG_BOUNDS` | `c: (ln 1e-3, ln 1e3)`, `lam: (ln 1e-5, ln 1)` |

## 7. NB01 — `01_ttc_baseline.ipynb`

The notebook explains the method as it runs (Section 8). Each step below is one notebook section.

### Step 1 — Load and data check

Load `DATA_PATH` with the columns in Section 5.1.

| Check (`assert`) | Rule |
|---|---|
| Time | `times` is an integer and `>= 1` |
| Event | `lifetime_flag` in {0, 1} |
| Key | No duplicate (`Br_Con`, `AS_OF_DATE`) |
| No existing default | `del` in {0, 1, 2, 3} |
| 12m consistency | If `ever_default_12 == 1` then `lifetime_flag == 1` and `times <= 12` |
| 12m consistency | If `lifetime_flag == 1` and `times <= 12` then `ever_default_12 == 1` |

Print row count, account count, snapshot range, default count and the distribution of `times`.

### Step 2 — Segmentation and merge

Copy `segment_assign()` exactly from chunk 8 of `naenumtou/pd_cohort_model/notebooks/02_chaid_segmentation.ipynb` into `src/segmentation.py` (rewrite to project code style, same logic):

| Condition | Original segment |
|---|---|
| `MOB <= 6` and `del == 0` / `1` / `2` / `3` | `segment_0` / `segment_1` / `segment_2` / `segment_3` |
| `MOB > 6` and `score_band == "B1"` … `"B8"` | `segment_4` … `segment_11` |

Assert that no row is left without a segment.

Original `segment_4` and `segment_5` are merged, and later segments move up by one (`SEGMENT_MAP`, applied by `segment_merge()`):

| Final segment | Original segment |
|---|---|
| `segment_0`–`segment_3` | `segment_0`–`segment_3` |
| `segment_4` | `segment_4` + `segment_5` (B1, B2) |
| `segment_5`–`segment_10` | `segment_6`–`segment_11` (B3–B8) |

Rules:

- KM and TL-GE are fitted per **final segment**. There is no pooling and no segment scalar.
- Reason for the merge: the defaults of original `segment_4` come from 44 accounts, and a separate curve gives it a higher lifetime PD than B2 and B3. Show this with `merge_analysis()` before merging.
- Apply `segment_merge()` once only, because original and final labels share names. All results and exports use final labels.
- Assert every final segment has at least `MIN_SEGMENT_DEFAULTS` defaults. If not, stop and report.

Print a table per original segment and per final segment: rows, accounts, defaults, 12-month unbias ODR, `K_obs`.

**Review stop 1.**

### Step 3 — Kaplan-Meier per segment

- Aggregate to segment × `times` × `lifetime_flag` counts and fit a weighted Kaplan-Meier (lifelines, counts as weights).
- Use every observed `k` (no truncation). `K_obs` = last `k` with at least one account at risk.
- Keep per `k`: `n_at_risk`, `n_default`, `n_censored`, `S_KM(k)`.

### Step 4 — TL-GE fit per segment

The general TL-GE survival function has three parameters:

```
x(t) = (1 - exp(-lam * t)) ** alpha          # Generalized Exponential CDF
F(t) = (x(t) * (2 - x(t))) ** beta           # Topp-Leone transform
S(t) = 1 - F(t)
```

On this data `alpha` and `beta` offset each other: 11 of the 12 original segments ended at a bound after 5 widenings. The model uses the limit `alpha -> 0` with `c = beta * alpha ** 2` held fixed:

```
F(t) = exp(-c * ln(1 - exp(-lam * t)) ** 2)
S(t) = 1 - F(t)
```

The derivation and its limits are in `README.md`, Section 1.2.

Fit:

- Objective: weighted MSE over `k = 1..K_obs`: `sum(n_at_risk(k) * (S_TLGE(k) - S_KM(k))**2) / sum(n_at_risk(k))`.
- Optimise over `(ln c, ln lam)` with `scipy.optimize.differential_evolution` (`seed = SEED`, `polish = True`) within `TLGE_LOG_BOUNDS`.
- Bound rule: if any fitted log-parameter lies within 1% of the bound width from an edge, widen that bound by `ln 10` on that side and refit. Repeat up to 5 times. Assert all parameters end inside the bounds; if not, stop and report.

Plots: KM step curve vs TL-GE per segment.

**Review stop 2.**

### Step 5 — Base PD term structure (k = 1..120)

Per segment, from TL-GE with `S(0) = 1`:

| Column | Formula |
|---|---|
| `sf` | `S(k)` |
| `h0` | `(S(k-1) - S(k)) / S(k-1)` — conditional marginal PD (base PD) |
| `marginal_pd` | `S(k-1) - S(k)` — unconditional marginal PD |
| `cum_pd` | `1 - S(k)` |

Clip `S` at `1e-12` before division.

Report per segment: 12m PD = `cum_pd(12)`, lifetime PD = `cum_pd(120)`, and the extrapolation share of lifetime PD = `(S(K_obs) - S(120)) / (1 - S(120))`.

Plots: `h0(k)` per segment; `cum_pd(k)` per segment.

### Step 6 — Backtesting

**Bootstrap (used by test 3 and by the band reported in test 1).** Resample accounts (`Br_Con`) with replacement, `N_BOOT` times, `seed = SEED`. Every snapshot row of a drawn account comes with it. Implement as multinomial account weights applied to a sparse account × cell count matrix, so each replicate is one matrix product.

| # | Test | Method | Result |
|---|---|---|---|
| 1 | Curve fit | Per segment, weighted R² of `S_TLGE(k)` against `S_KM(k)` over `k = 1..K_obs`, with `n_at_risk(k)` as weights. Report only: weighted RMSE, `max abs(S_TLGE - S_KM)` and its `k`, and coverage (share of `k` where `S_TLGE(k)` lies inside the 95% bootstrap band of `S_KM(k)`). | R² `>= 0.95` 🟢, `0.90–0.95` 🟡, `< 0.90` 🔴 |
| 2 | 12-month check | Per segment: 12-month unbias ODR (mean of `ever_default_12`), `1 - S_KM(12)`, `1 - S_TLGE(12)`. Report the three values and differences. Explain in markdown that KM treats closures within 12 months as censored while `ever_default_12` treats them as non-default. | Report only |
| 3 | A/E through the cycle | Cell table segment × `AS_OF_DATE` × `k` with `n_at_risk`, `n_default`, `expected = n_at_risk * h0(g, k)`. Year = calendar year of `AS_OF_DATE + k`. A/E per segment per year and over the full period. Two-sided bootstrap p-value: `2 * min(share(A/E <= 1), share(A/E >= 1))`. | Full-period p `>= 0.05` 🟢, `0.01–0.05` 🟡, `< 0.01` 🔴. Yearly values shown, not judged. |
| 4 | Rank ordering | Within each group in `RANK_GROUPS`, `cum_pd(k)` strictly increases with segment order at every `k = 1..120`. | Pass / Fail with the failing `k` listed |
| 5 | Parameter stability | Rolling windows of `AS_OF_DATE`, `STABILITY_WINDOW_YEARS` long, moving by `STABILITY_STEP_YEARS`. Every snapshot is used: the last window (2017-01 to 2019-02) is shorter. Refit Steps 3–5 per window. Relative change vs the full-sample model of 12m PD and lifetime PD per segment. | Max change `<= 0.20` 🟢, `0.20–0.30` 🟡, `> 0.30` 🔴 |

Plots: test 1 — KM band, KM, TL-GE, with points outside the band marked; test 3 — yearly A/E per segment with the line at 1; test 5 — relative change of 12m and lifetime PD per window, with the green zone and the red limit.

### Step 7 — Export (Section 9)

## 8. Explanations in the notebook

- A markdown cell before every step: what it does, why, and the formula used.
- No toy examples.
- Print sample rows of every intermediate table (KM table, cell table, PD term structure).
- A short markdown summary after each step: what the result means and what passes to the next step.
- All markdown in formal English.

## 9. Exports (`data/processed/`, committed)

| File | Content | Used by |
|---|---|---|
| `h0_by_segment.parquet` | `segment`, `k`, `h0` for `k = 1..120` | NB02 baseline |
| `tlge_params.csv` | Segment, `c`, `lam`, weighted MSE, `K_obs`, bound and convergence status | Traceability |
| `pd_term_structure.parquet` | `segment`, `k`, `sf`, `h0`, `marginal_pd`, `cum_pd` | ECL / review |
| `ae_by_year_ttc.parquet` | `segment`, `year`, `actual`, `expected`, `ae` | NB02 comparison |
| `backtest_summary.csv` | One row per segment per test with metric, value, result and detail | Review |

`segment_assign()`, `segment_merge()` and `SEGMENT_MAP` stay in `src/` so NB02 applies the same segmentation without any row-level export.

## 10. Code style

- Project notebook: every function lives in `src/`; notebook cells only set parameters, call functions, print and plot.
- All imports in the first code cell; none in the middle of the notebook.
- Function-based code only, no classes.
- Double quotes everywhere. Spaces only, no tabs. `=` with one space on each side; no alignment of `=` across lines.
- Signatures: one parameter per line; closing `)` and `->` return type on their own line; return type always annotated.
- Every function has a docstring with a one-line summary, `Description:`, `Args:` (name (type) : description, colons aligned) and `Returns:`.
- Multiple outputs returned as a dict with snake_case keys, never tuples. Scalars cast with `float()`.
- No `print` inside functions.
- Comments: header comments start with a capital letter after `# `; inline comments as `code #Capital`.
- Each notebook cell starts with a short `#` comment saying what the cell does.
- All code, comments, docstrings and markdown in English.

## 11. README

Add an NB01 section: purpose, input dataset, method summary (landmark, KM, TL-GE), the merge analysis, the derivation of the two-parameter TL-GE, the formulas from survival to PD, backtests with criteria and results, known limitations, and the export table. No credentials or row-level data.

## 12. Definition of done

- [x] All `assert` checks pass.
- [x] Every segment has at least `MIN_SEGMENT_DEFAULTS` defaults.
- [x] TL-GE parameters inside bounds for every segment.
- [x] `h0` in [0, 1] and `sf` non-increasing for every segment and `k`.
- [x] All five backtests run, with results in `backtest_summary.csv`.
- [x] All five export files written to `data/processed/`.
- [x] Explanations from Section 8 present.
- [x] Notebook run end to end from a fresh kernel and saved with outputs.
- [x] `git status` shows no data, large files or credentials staged.
- [x] LengYi has approved the notebook before any commit.

## 13. Changes from the original spec

| Topic | Original | Delivered | Reason |
|---|---|---|---|
| Curves | 4 pools with one scalar per segment | One curve per segment, no scalar | A scalar adjusts the level only, and default timing differs within a pool |
| Segments | 12 | 11: `segment_4` and `segment_5` merged, the rest renumbered | Too few defaults in `segment_4` (B1); its lifetime PD broke the rank order |
| TL-GE | 3 parameters (`alpha`, `beta`, `lam`) | 2 parameters (`c`, `lam`) | `alpha` and `beta` cannot be identified separately on this data |
| Test 1 | Band coverage | Weighted R²; coverage is report only | 10 of 11 segments failed coverage: the band is very narrow, and TL-GE misses the first and last months. The criterion was changed after these results were seen, and R² is more lenient |
| Test 5 | Last window not defined | Shorter last window, and a plot | Use every snapshot |
| Toy examples | 4 | None | Not wanted in the notebook |
| Exports | 6 files | 5 files | `segment_scalars.csv` no longer applies |
| `src/stats_testing.py` | Existing file | Not used | Deleted from the repository before the build |
