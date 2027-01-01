import numpy as np
import pandas as pd

from src.km import km_fit
from src.tlge import tlge_fit, tlge_sf


def segment_assign(
    mob: pd.Series,
    score: pd.Series,
    bucket: pd.Series
) -> pd.Series:

    """
    Assign each row to one of the 12 risk segments.

    Description:
        Same rules as segment_assign() in pd_cohort_model, notebook
        02_chaid_segmentation, written as vectorised conditions:
            1. MOB <= 6 : segment_0 to segment_3 by delinquency bucket 0 to 3.
            2. MOB > 6  : segment_4 to segment_11 by score band B1 to B8.
        Rows matching no rule are returned as missing.

    Args:
        mob (pd.Series)     : Months on book at snapshot.
        score (pd.Series)   : Score band, "B1" to "B8".
        bucket (pd.Series)  : Delinquency bucket at snapshot, 0 to 3.

    Returns:
        pd.Series: Segment label per row, missing if no rule applies.
    """

    segment = pd.Series(np.nan, index = mob.index, dtype = "object")

    # New accounts are segmented by delinquency bucket
    for i in range(4):
        segment[(mob <= 6) & (bucket == i)] = f"segment_{i}"

    # Seasoned accounts are segmented by score band
    for i in range(8):
        segment[(mob > 6) & (score == f"B{i + 1}")] = f"segment_{i + 4}"

    return segment


def segment_merge(
    segment: pd.Series,
    segment_map: dict
) -> pd.Series:

    """
    Convert the 12 original segments into the final segments.

    Description:
        Original segment_4 and segment_5 become the new segment_4, and every
        later segment moves up by one. Apply this once only: the original and
        the final labels use the same names for different groups.

    Args:
        segment (pd.Series) : Segment label per row from segment_assign().
        segment_map (dict)  : Original label to final label.

    Returns:
        pd.Series: Final segment label per row.
    """

    return segment.map(segment_map)


def segment_summary(
    df: pd.DataFrame,
    segment_col: str,
    id_col: str,
    time_col: str,
    event_col: str,
    odr12_col: str
) -> pd.DataFrame:

    """
    Summarise the sample size and default experience per segment.

    Description:
        Counts rows, distinct accounts and defaults per segment, with the
        12-month unbias ODR (mean of the 12-month default flag) and the last
        observed month. An account can appear in several segments over its
        life, so accounts do not add up across segments.

    Args:
        df (pd.DataFrame)   : Training sample with a segment column.
        segment_col (str)   : Segment column.
        id_col (str)        : Account ID column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.
        odr12_col (str)     : 12-month default flag column.

    Returns:
        pd.DataFrame: One row per segment, in segment order.
    """

    summary = df.groupby(segment_col).agg(
        rows = (event_col, "size"),
        accounts = (id_col, "nunique"),
        defaults = (event_col, "sum"),
        odr_12m = (odr12_col, "mean"),
        k_obs = (time_col, "max")
    )
    order = sorted(summary.index, key = lambda s: int(s.split("_")[1])) #Numeric order, segment_10 after segment_9

    return summary.loc[order]


def merge_analysis(
    df: pd.DataFrame,
    groups: dict,
    segment_col: str,
    id_col: str,
    time_col: str,
    event_col: str,
    odr12_col: str,
    log_bounds: dict,
    seed: int,
    horizon: int
) -> pd.DataFrame:

    """
    Compare candidate segment groups before merging them.

    Description:
        Fits Kaplan-Meier and TL-GE on each group and reports the amount of
        data behind the curve next to the resulting PDs.

    Args:
        df (pd.DataFrame)   : Training sample with the original segments.
        groups (dict)       : Group name to list of original segments.
        segment_col (str)   : Segment column.
        id_col (str)        : Account ID column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.
        odr12_col (str)     : 12-month default flag column.
        log_bounds (dict)   : Lower and upper log bound per TL-GE parameter.
        seed (int)          : Random seed of the optimiser.
        horizon (int)       : Lifetime horizon in months.

    Returns:
        pd.DataFrame: One column per group, one row per measure.
    """

    columns = {}
    for name, segments in groups.items():
        sample = df[df[segment_col].isin(segments)]
        km = km_fit(df = sample, time_col = time_col, event_col = event_col)
        fit = tlge_fit(km = km, log_bounds = log_bounds, seed = seed)
        pd_tlge = 1 - tlge_sf(t = np.array([12, 60, horizon]), c = fit["c"], lam = fit["lam"])
        columns[name] = {
            "rows": len(sample),
            "accounts": sample[id_col].nunique(),
            "default_rows": int(sample[event_col].sum()),
            "default_accounts": sample.loc[sample[event_col] == 1, id_col].nunique(),
            "at_risk_36": int(km["n_at_risk"].get(36, 0)),
            "at_risk_48": int(km["n_at_risk"].get(48, 0)),
            "at_risk_60": int(km["n_at_risk"].get(60, 0)),
            "odr_12m": float(sample[odr12_col].mean()),
            "pd_12_tlge": float(pd_tlge[0]),
            "pd_60_km": float(1 - km["sf_km"].get(60, np.nan)),
            "pd_60_tlge": float(pd_tlge[1]),
            f"pd_{horizon}_tlge": float(pd_tlge[2])
        }

    return pd.DataFrame(columns)
