import pandas as pd
from lifelines import KaplanMeierFitter

from src.survival_data import risk_table


def km_fit(
    df: pd.DataFrame,
    time_col: str,
    event_col: str
) -> pd.DataFrame:

    """
    Fit a weighted Kaplan-Meier curve on aggregated counts.

    Description:
        Rows are aggregated to time x event counts and passed to lifelines
        with the counts as weights, which gives the same curve as the
        row-level fit. Every observed month is kept, without truncation.

    Args:
        df (pd.DataFrame)   : Survival sample, one row per observation.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.

    Returns:
        pd.DataFrame: n_at_risk, n_default, n_censored and sf_km indexed by k.
    """

    counts = df.groupby([time_col, event_col]).size().reset_index(name = "n")
    table = risk_table(df = df, time_col = time_col, event_col = event_col)

    # Fit Kaplan-Meier with counts as weights
    km = KaplanMeierFitter()
    km.fit(
        durations = counts[time_col],
        event_observed = counts[event_col],
        weights = counts["n"]
    )
    table["sf_km"] = km.survival_function_at_times(table.index).to_numpy()

    return table


def km_by_segment(
    df: pd.DataFrame,
    segments: list,
    segment_col: str,
    time_col: str,
    event_col: str
) -> pd.DataFrame:

    """
    Fit one Kaplan-Meier curve per segment.

    Description:
        Calls km_fit() on each segment and stacks the results.

    Args:
        df (pd.DataFrame)   : Training sample with a segment column.
        segments (list)     : Segment labels in display order.
        segment_col (str)   : Segment column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.

    Returns:
        pd.DataFrame: km_fit() output indexed by segment and k.
    """

    tables = {
        segment: km_fit(
            df = df[df[segment_col] == segment],
            time_col = time_col,
            event_col = event_col
        )
        for segment in segments
    }

    return pd.concat(tables, names = ["segment"])
