import numpy as np
import pandas as pd


def load_mev(
    path: str
) -> pd.DataFrame:

    """
    Load the raw macroeconomic variables.

    Description:
        Reads the MEV file, drops the calendar helper columns and sets the
        month as index.

    Args:
        path (str)  : Path of the MEV file.

    Returns:
        pd.DataFrame: Raw MEVs indexed by month-end date.
    """

    raw = pd.read_csv(path).drop(columns = ["Year", "Quarter", "Month"])
    raw["Date"] = pd.to_datetime(raw["Date"])

    return raw.set_index("Date")


def mev_transformation(
    raw: pd.DataFrame,
    mev_type: dict,
    mev_sign: dict
) -> dict:

    """
    Transform the macroeconomic variables.

    Description:
        Same transformations as mev_transformation() in pd_cohort_model:
            1. Linear interpolation of quarterly series to months.
            2. First transformation: year-on-year change (_C, difference for
               rates and percent change otherwise), natural logarithm (_LN),
               moving average over 3, 6, 9 and 12 months (_MA).
            3. Second transformation: lag of 3, 6, 9 and 12 months (_LAG) of
               every series from step 2, including the original.
        Every transformed series keeps the expected sign of its source MEV.

    Args:
        raw (pd.DataFrame)  : Raw MEVs from load_mev().
        mev_type (dict)     : Source MEV to type; "Rate" uses a difference.
        mev_sign (dict)     : Source MEV to expected sign (1, -1 or 0).

    Returns:
        dict: {
            data (pd.DataFrame)     : transformed MEVs, one column per series,
            info (pd.DataFrame)     : source MEV and expected sign per series
        }
    """

    base = raw.interpolate(method = "linear", axis = 0)
    rate = [c for c in base.columns if mev_type[c] == "Rate"]
    other = [c for c in base.columns if mev_type[c] != "Rate"]

    # First transformation
    with np.errstate(divide = "ignore"):
        log = np.log(base).replace([np.inf, -np.inf], 0) #ln(0) is set to 0, as in pd_cohort_model
    parts = [
        (base, ""),
        (base[rate].diff(12), "_C"),
        (base[other].pct_change(12), "_C"),
        (log, "_LN")
    ]
    parts += [(base.rolling(w).mean(), f"_MA{w}M") for w in (3, 6, 9, 12)]
    source = {f"{c}{suffix}": c for part, suffix in parts for c in part.columns}
    first = pd.concat([part.add_suffix(suffix) for part, suffix in parts], axis = 1)

    # Second transformation
    lags = {lag: first.shift(lag).add_suffix(f"_LAG{lag}M") for lag in (3, 6, 9, 12)}
    source |= {f"{c}_LAG{lag}M": source[c] for lag in lags for c in first.columns}
    data = pd.concat([first, *lags.values()], axis = 1)

    info = pd.DataFrame({"group": pd.Series(source)}).loc[data.columns]
    info["sign"] = info["group"].map(mev_sign)

    return {
        "data": data,
        "info": info.rename_axis("mev")
    }


def monthly_default(
    cells: pd.DataFrame,
    period_col: str
) -> pd.DataFrame:

    """
    Sum actual and expected defaults per calendar month.

    Description:
        The calendar month of a cell is its snapshot month plus k. Months
        before the first observed default are removed, as in pd_cohort_model.

    Args:
        cells (pd.DataFrame)    : cell_table() output.
        period_col (str)        : Snapshot month column.

    Returns:
        pd.DataFrame: n_at_risk, actual, expected and ae per month-end date.
    """

    month = (cells[period_col].dt.to_period("M").astype("int64") + cells["k"]).rename("Date")
    table = cells.groupby(month)[["n_at_risk", "n_default", "expected"]].sum()
    table.index = pd.PeriodIndex.from_ordinals(table.index, freq = "M").to_timestamp("M").normalize()
    table = table.rename(columns = {"n_default": "actual"}).rename_axis("Date")
    table = table[table["actual"].ne(0).cumsum() > 0]
    table["ae"] = table["actual"] / table["expected"]

    return table
