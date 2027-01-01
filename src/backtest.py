import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.km import km_by_segment
from src.pd_term import term_structure
from src.tlge import tlge_by_segment


def traffic_light(
    value: float,
    green: float,
    amber: float,
    higher_is_better: bool = True
) -> str:

    """
    Convert a metric into a traffic light.

    Description:
        With higher_is_better, green needs value >= green and amber needs
        value >= amber. Otherwise the comparisons are value <= threshold.

    Args:
        value (float)               : Metric value.
        green (float)               : Green threshold.
        amber (float)               : Amber threshold.
        higher_is_better (bool)     : Direction of the metric (Default: True).

    Returns:
        str: "🟢", "🟡" or "🔴".
    """

    sign = 1 if higher_is_better else -1
    if sign * value >= sign * green:
        return "🟢"
    if sign * value >= sign * amber:
        return "🟡"

    return "🔴"


def bootstrap_weights(
    n_account: int,
    n_boot: int,
    seed: int
) -> np.ndarray:

    """
    Draw bootstrap weights by resampling accounts with replacement.

    Description:
        Each replicate draws n_account accounts from a multinomial with equal
        probabilities. The weight is the number of times an account is drawn,
        and applies to every snapshot row of that account.

    Args:
        n_account (int) : Number of distinct accounts.
        n_boot (int)    : Number of replicates.
        seed (int)      : Random seed.

    Returns:
        np.ndarray: Weights, accounts in rows and replicates in columns.
    """

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_account, np.full(n_account, 1 / n_account), size = n_boot)

    return weights.T.astype(np.float64)


def cell_table(
    df: pd.DataFrame,
    term: pd.DataFrame,
    segment_col: str,
    period_col: str,
    time_col: str,
    event_col: str
) -> pd.DataFrame:

    """
    Build actual and expected defaults per segment, snapshot and month.

    Description:
        expected = n_at_risk * h0(segment, k). The calendar year of a cell is
        the year of the snapshot month plus k.

    Args:
        df (pd.DataFrame)   : Training sample with a segment column.
        term (pd.DataFrame) : term_structure() output.
        segment_col (str)   : Segment column.
        period_col (str)    : Snapshot month column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.

    Returns:
        pd.DataFrame: segment, snapshot, k, year, n_at_risk, n_default and expected.
    """

    counts = df.groupby([segment_col, period_col, time_col])[event_col].agg(["size", "sum"])
    k = pd.RangeIndex(1, int(df[time_col].max()) + 1, name = "k")
    n_exit = counts["size"].unstack(time_col).reindex(columns = k).fillna(0)
    n_default = counts["sum"].unstack(time_col).reindex(columns = k).fillna(0)
    n_at_risk = n_exit.iloc[:, ::-1].cumsum(axis = 1).iloc[:, ::-1]

    cells = pd.DataFrame({
        "n_at_risk": n_at_risk.stack(),
        "n_default": n_default.stack()
    }).astype(int).reset_index()
    cells = cells[cells["n_at_risk"] > 0].rename(columns = {segment_col: "segment"})

    # Add calendar year and expected defaults
    month = cells[period_col].dt.year * 12 + cells[period_col].dt.month - 1 + cells["k"]
    cells["year"] = month // 12
    cells = cells.merge(term[["segment", "k", "h0"]], on = ["segment", "k"], how = "left")
    cells["expected"] = cells["n_at_risk"] * cells["h0"]

    return cells[["segment", period_col, "k", "year", "n_at_risk", "n_default", "expected"]]


def test_curve_fit(
    df: pd.DataFrame,
    km: pd.DataFrame,
    term: pd.DataFrame,
    weights: np.ndarray,
    segment_col: str,
    id_col: str,
    time_col: str,
    event_col: str,
    ci_level: float,
    green: float,
    amber: float
) -> dict:

    """
    Test 1: weighted R2 of the TL-GE curve against Kaplan-Meier.

    Description:
        R2 = 1 - sum(w * (S_TLGE - S_KM) ** 2) / sum(w * (S_KM - mean) ** 2),
        where w is the number of accounts at risk and mean is the weighted
        mean of S_KM. The weights are those of the TL-GE fit. RMSE, the
        largest gap and the band coverage are reported and not judged.
        Kaplan-Meier is recomputed on every bootstrap replicate from a sparse
        account x month count matrix. A month with no account at risk in a
        replicate leaves the curve unchanged.

    Args:
        df (pd.DataFrame)       : Training sample with a segment column.
        km (pd.DataFrame)       : km_by_segment() output.
        term (pd.DataFrame)     : term_structure() output.
        weights (np.ndarray)    : bootstrap_weights() output.
        segment_col (str)       : Segment column.
        id_col (str)            : Account ID column.
        time_col (str)          : Months from observation to default or censoring.
        event_col (str)         : Lifetime default flag column.
        ci_level (float)        : Confidence level of the band.
        green (float)           : Green threshold of R2.
        amber (float)           : Amber threshold of R2.

    Returns:
        dict: {
            summary (pd.DataFrame)  : r2, rmse, max_gap, k_max_gap, coverage and result per segment,
            curve (pd.DataFrame)    : segment, k, sf_km, sf, lower, upper and inside
        }
    """

    account = pd.factorize(df[id_col], sort = True)[0]
    tail = (1 - ci_level) / 2
    curves = []
    rows = {}

    for segment, table in km.groupby(level = "segment", sort = False):
        k_obs = len(table)
        mask = (df[segment_col] == segment).to_numpy()
        row, col = account[mask], df.loc[mask, time_col].to_numpy() - 1
        event = df.loc[mask, event_col].to_numpy(dtype = float)
        shape = (weights.shape[0], k_obs)

        # Counts per month for every replicate
        n_exit = csr_matrix((np.ones(len(row)), (row, col)), shape = shape).T @ weights
        n_default = csr_matrix((event, (row, col)), shape = shape).T @ weights
        n_at_risk = n_exit[::-1].cumsum(axis = 0)[::-1]
        hazard = np.divide(n_default, n_at_risk, out = np.zeros_like(n_default), where = n_at_risk > 0)
        lower, upper = np.quantile(np.cumprod(1 - hazard, axis = 0), [tail, 1 - tail], axis = 1)

        # Compare TL-GE with the band
        curve = pd.DataFrame({
            "segment": segment,
            "k": np.arange(1, k_obs + 1),
            "sf_km": table["sf_km"].to_numpy(),
            "sf": term.loc[term["segment"] == segment, "sf"].to_numpy()[:k_obs],
            "lower": lower,
            "upper": upper
        })
        curve["inside"] = curve["sf"].between(curve["lower"], curve["upper"])
        gap = (curve["sf"] - curve["sf_km"]).abs()

        # Weighted R2 with accounts at risk as weights
        weight = table["n_at_risk"].to_numpy() / table["n_at_risk"].sum()
        mse = float(np.sum(weight * gap ** 2))
        mean = np.sum(weight * curve["sf_km"])
        r2 = float(1 - mse / np.sum(weight * (curve["sf_km"] - mean) ** 2))
        curves.append(curve)
        rows[segment] = {
            "r2": r2,
            "rmse": float(np.sqrt(mse)),
            "max_gap": float(gap.max()),
            "k_max_gap": int(curve.loc[gap.idxmax(), "k"]),
            "coverage": float(curve["inside"].mean()),
            "result": traffic_light(value = r2, green = green, amber = amber)
        }

    return {
        "summary": pd.DataFrame.from_dict(rows, orient = "index").rename_axis("segment"),
        "curve": pd.concat(curves, ignore_index = True)
    }


def test_pd_12m(
    df: pd.DataFrame,
    km: pd.DataFrame,
    term: pd.DataFrame,
    segment_col: str,
    odr12_col: str
) -> pd.DataFrame:

    """
    Test 2: compare the 12-month unbias ODR with Kaplan-Meier and TL-GE.

    Description:
        Report only. Kaplan-Meier treats closures as censored, while the
        unbias ODR keeps them in the denominator as non-defaults.

    Args:
        df (pd.DataFrame)   : Training sample with a segment column.
        km (pd.DataFrame)   : km_by_segment() output.
        term (pd.DataFrame) : term_structure() output.
        segment_col (str)   : Segment column.
        odr12_col (str)     : 12-month default flag column.

    Returns:
        pd.DataFrame: odr_12m, pd_12m_km, pd_12m_tlge and their differences.
    """

    table = pd.DataFrame({
        "odr_12m": df.groupby(segment_col)[odr12_col].mean(),
        "pd_12m_km": 1 - km["sf_km"].xs(12, level = "k"),
        "pd_12m_tlge": term[term["k"] == 12].set_index("segment")["cum_pd"]
    }).loc[km.index.get_level_values("segment").unique()]
    table["km_minus_odr"] = table["pd_12m_km"] - table["odr_12m"]
    table["tlge_minus_km"] = table["pd_12m_tlge"] - table["pd_12m_km"]
    table["tlge_minus_odr"] = table["pd_12m_tlge"] - table["odr_12m"]

    return table.rename_axis("segment")


def test_ae(
    df: pd.DataFrame,
    cells: pd.DataFrame,
    term: pd.DataFrame,
    weights: np.ndarray,
    segments: list,
    segment_col: str,
    id_col: str,
    time_col: str,
    event_col: str,
    green: float,
    amber: float
) -> dict:

    """
    Test 3: actual over expected defaults through the cycle.

    Description:
        A/E per year comes from the cell table. The p-value of the full-period
        A/E uses account-level actual and expected totals: the expected
        defaults of a row are the sum of h0(k) for k = 1 to times.
            p = 2 * min(share(A/E <= 1), share(A/E >= 1)), capped at 1

    Args:
        df (pd.DataFrame)       : Training sample with a segment column.
        cells (pd.DataFrame)    : cell_table() output.
        term (pd.DataFrame)     : term_structure() output.
        weights (np.ndarray)    : bootstrap_weights() output.
        segments (list)         : Segment labels in display order.
        segment_col (str)       : Segment column.
        id_col (str)            : Account ID column.
        time_col (str)          : Months from observation to default or censoring.
        event_col (str)         : Lifetime default flag column.
        green (float)           : Green threshold of the p-value.
        amber (float)           : Amber threshold of the p-value.

    Returns:
        dict: {
            summary (pd.DataFrame)  : actual, expected, ae, p_value and result per segment,
            ae_year (pd.DataFrame)  : segment, year, actual, expected and ae
        }
    """

    # A/E per calendar year
    ae_year = (
        cells.groupby(["segment", "year"])[["n_default", "expected"]].sum()
        .rename(columns = {"n_default": "actual"})
        .loc[segments]
        .reset_index()
    )
    ae_year["ae"] = ae_year["actual"] / ae_year["expected"]

    # Expected defaults of each row over its observed months
    cum_h0 = term.assign(cum_h0 = term.groupby("segment")["h0"].cumsum()).set_index(["segment", "k"])["cum_h0"]
    account = pd.factorize(df[id_col], sort = True)[0]
    rows = {}

    for segment in segments:
        mask = (df[segment_col] == segment).to_numpy()
        expected_row = cum_h0.loc[segment].to_numpy()[df.loc[mask, time_col].to_numpy() - 1]
        event = df.loc[mask, event_col].to_numpy(dtype = float)
        actual = np.bincount(account[mask], weights = event, minlength = weights.shape[0])
        expected = np.bincount(account[mask], weights = expected_row, minlength = weights.shape[0])

        # Bootstrap distribution of A/E
        ae_boot = (actual @ weights) / (expected @ weights)
        p_value = min(1.0, 2 * min(float(np.mean(ae_boot <= 1)), float(np.mean(ae_boot >= 1))))
        rows[segment] = {
            "actual": int(actual.sum()),
            "expected": float(expected.sum()),
            "ae": float(actual.sum() / expected.sum()),
            "p_value": p_value,
            "result": traffic_light(value = p_value, green = green, amber = amber)
        }

    return {
        "summary": pd.DataFrame.from_dict(rows, orient = "index").rename_axis("segment"),
        "ae_year": ae_year
    }


def test_rank(
    term: pd.DataFrame,
    rank_groups: list
) -> pd.DataFrame:

    """
    Test 4: cumulative PD strictly increases with segment order at every month.

    Description:
        Each segment is compared with the previous segment of its group. The
        first segment of a group has nothing to compare with and passes.

    Args:
        term (pd.DataFrame)     : term_structure() output.
        rank_groups (list)      : Lists of segments in risk order.

    Returns:
        pd.DataFrame: compared_with, n_fail, failing_k and result per segment.
    """

    cum_pd = term.pivot(index = "k", columns = "segment", values = "cum_pd")
    rows = {}

    for group in rank_groups:
        for previous, segment in zip([None] + group[:-1], group):
            fail = [] if previous is None else cum_pd.index[cum_pd[segment] <= cum_pd[previous]].tolist()
            rows[segment] = {
                "compared_with": previous or "First in group",
                "n_fail": len(fail),
                "failing_k": ", ".join(str(k) for k in fail),
                "result": "Fail" if fail else "Pass"
            }

    return pd.DataFrame.from_dict(rows, orient = "index").rename_axis("segment")


def stability_windows(
    period: pd.Series,
    window_years: int,
    step_years: int
) -> list:

    """
    List the rolling snapshot windows that together cover every snapshot.

    Description:
        Windows start at the first snapshot and move by step_years. The last
        window ends at the last snapshot and can be shorter than window_years.

    Args:
        period (pd.Series)      : Snapshot month per row.
        window_years (int)      : Window length in years.
        step_years (int)        : Step between windows in years.

    Returns:
        list: Dicts with start (pd.Period) and end (pd.Period) per window.
    """

    first, last = period.min().to_period("M"), period.max().to_period("M")
    windows = []
    start = first
    while not windows or windows[-1]["end"] < last:
        windows.append({
            "start": start,
            "end": min(start + 12 * window_years - 1, last)
        })
        start = start + 12 * step_years

    return windows


def test_stability(
    df: pd.DataFrame,
    term: pd.DataFrame,
    segments: list,
    segment_col: str,
    period_col: str,
    time_col: str,
    event_col: str,
    log_bounds: dict,
    seed: int,
    horizon: int,
    window_years: int,
    step_years: int,
    green: float,
    amber: float
) -> dict:

    """
    Test 5: refit the model on rolling windows and compare the PDs.

    Description:
        Kaplan-Meier, TL-GE and the term structure are rebuilt per window.
        Relative change = window PD / full-sample PD - 1, for the 12-month and
        the lifetime PD. The result uses the largest absolute change.

    Args:
        df (pd.DataFrame)   : Training sample with a segment column.
        term (pd.DataFrame) : term_structure() output on the full sample.
        segments (list)     : Segment labels in display order.
        segment_col (str)   : Segment column.
        period_col (str)    : Snapshot month column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.
        log_bounds (dict)   : Lower and upper log bound per TL-GE parameter.
        seed (int)          : Random seed of the optimiser.
        horizon (int)       : Lifetime horizon in months.
        window_years (int)  : Window length in years.
        step_years (int)    : Step between windows in years.
        green (float)       : Green threshold of the largest change.
        amber (float)       : Amber threshold of the largest change.

    Returns:
        dict: {
            summary (pd.DataFrame)  : largest change per PD and result per segment,
            windows (pd.DataFrame)  : PDs, changes and fit status per window and segment
        }
    """

    full = term.pivot(index = "segment", columns = "k", values = "cum_pd").loc[segments]
    period = df[period_col].dt.to_period("M")
    tables = []

    for window in stability_windows(period = df[period_col], window_years = window_years, step_years = step_years):
        sample = df[(period >= window["start"]) & (period <= window["end"])]
        km = km_by_segment(
            df = sample,
            segments = segments,
            segment_col = segment_col,
            time_col = time_col,
            event_col = event_col
        )
        params = tlge_by_segment(km = km, log_bounds = log_bounds, seed = seed)
        cum_pd = (
            term_structure(params = params, horizon = horizon)
            .pivot(index = "segment", columns = "k", values = "cum_pd")
            .loc[segments]
        )
        tables.append(pd.DataFrame({
            "window": f"{window['start']} to {window['end']}",
            "defaults": sample.groupby(segment_col)[event_col].sum().loc[segments],
            "k_obs": params["k_obs"],
            "pd_12m": cum_pd[12],
            "pd_lifetime": cum_pd[horizon],
            "change_12m": cum_pd[12] / full[12] - 1,
            "change_lifetime": cum_pd[horizon] / full[horizon] - 1,
            "fit_ok": params["inside_bounds"] & params["converged"]
        }).rename_axis("segment").reset_index())

    windows = pd.concat(tables, ignore_index = True)
    summary = windows.assign(
        max_change_12m = windows["change_12m"].abs(),
        max_change_lifetime = windows["change_lifetime"].abs()
    ).groupby("segment")[["max_change_12m", "max_change_lifetime"]].max().loc[segments]
    summary["max_change"] = summary.max(axis = 1)
    summary["result"] = [
        traffic_light(value = v, green = green, amber = amber, higher_is_better = False)
        for v in summary["max_change"]
    ]

    return {
        "summary": summary,
        "windows": windows
    }


def backtest_summary(
    curve_fit: pd.DataFrame,
    pd_12m: pd.DataFrame,
    ae: pd.DataFrame,
    rank: pd.DataFrame,
    stability: pd.DataFrame
) -> pd.DataFrame:

    """
    Stack the five backtests into one table.

    Description:
        One row per segment per test, with the metric that drives the result.

    Args:
        curve_fit (pd.DataFrame)    : Summary of test_curve_fit().
        pd_12m (pd.DataFrame)       : Output of test_pd_12m().
        ae (pd.DataFrame)           : Summary of test_ae().
        rank (pd.DataFrame)         : Output of test_rank().
        stability (pd.DataFrame)    : Summary of test_stability().

    Returns:
        pd.DataFrame: test, segment, metric, value, result and detail.
    """

    parts = [
        ("1 Curve fit", "weighted_r2", curve_fit["r2"], curve_fit["result"],
            [
                f"RMSE {r:.4f}, max gap {g:.4f} at k = {k}, band coverage {c:.4f}"
                for r, g, k, c in zip(curve_fit["rmse"], curve_fit["max_gap"], curve_fit["k_max_gap"], curve_fit["coverage"])
            ]),
        ("2 12-month check", "tlge_minus_odr", pd_12m["tlge_minus_odr"], "Report only",
            [f"ODR {o:.4f}, KM {k:.4f}, TL-GE {t:.4f}" for o, k, t in zip(pd_12m["odr_12m"], pd_12m["pd_12m_km"], pd_12m["pd_12m_tlge"])]),
        ("3 A/E through the cycle", "p_value", ae["p_value"], ae["result"],
            [f"A/E {v:.4f}" for v in ae["ae"]]),
        ("4 Rank ordering", "n_fail", rank["n_fail"], rank["result"],
            [f"Failing k: {k}" if k else "" for k in rank["failing_k"]]),
        ("5 Parameter stability", "max_change", stability["max_change"], stability["result"],
            [f"12m {a:.4f}, lifetime {b:.4f}" for a, b in zip(stability["max_change_12m"], stability["max_change_lifetime"])])
    ]

    return pd.concat([
        pd.DataFrame({
            "test": test,
            "segment": value.index,
            "metric": metric,
            "value": value.to_numpy(dtype = float),
            "result": result if isinstance(result, str) else result.to_numpy(),
            "detail": detail
        })
        for test, metric, value, result, detail in parts
    ], ignore_index = True)
