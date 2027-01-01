import pandas as pd


def check_input(
    df: pd.DataFrame,
    id_col: str,
    period_col: str,
    time_col: str,
    event_col: str,
    odr12_col: str,
    bucket_col: str
) -> dict:

    """
    Count the rows that violate each input data rule.

    Description:
        Returns violation counts only. The notebook asserts that every
        count is zero, so each rule stays visible where it is applied.

    Args:
        df (pd.DataFrame)   : Training sample.
        id_col (str)        : Account ID column.
        period_col (str)    : Snapshot month column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.
        odr12_col (str)     : 12-month default flag column.
        bucket_col (str)    : Delinquency bucket column.

    Returns:
        dict: {
            time (int)              : times not an integer or below 1,
            event (int)             : lifetime flag not in {0, 1},
            key (int)               : duplicated account and snapshot,
            existing_default (int)  : bucket not in {0, 1, 2, 3},
            odr12_not_in_time (int) : 12-month default without default at times <= 12,
            time_not_in_odr12 (int) : default at times <= 12 without 12-month default
        }
    """

    valid_time = (df[time_col] >= 1) & (df[time_col] % 1 == 0)
    default_12 = (df[event_col] == 1) & (df[time_col] <= 12)
    flag_12 = df[odr12_col] == 1

    return {
        "time": int((~valid_time).sum()),
        "event": int((~df[event_col].isin([0, 1])).sum()),
        "key": int(df.duplicated([id_col, period_col]).sum()),
        "existing_default": int((~df[bucket_col].isin([0, 1, 2, 3])).sum()),
        "odr12_not_in_time": int((flag_12 & ~default_12).sum()),
        "time_not_in_odr12": int((default_12 & ~flag_12).sum())
    }


def data_overview(
    df: pd.DataFrame,
    id_col: str,
    period_col: str,
    time_col: str,
    event_col: str
) -> dict:

    """
    Summarise the size and coverage of the training sample.

    Description:
        The end month of a row is its snapshot month plus times. An account
        with more than one end month has more than one exit in the sample;
        each row then ends at the first exit after its own snapshot.

    Args:
        df (pd.DataFrame)   : Training sample.
        id_col (str)        : Account ID column.
        period_col (str)    : Snapshot month column.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.

    Returns:
        dict: {
            rows (int)                  : number of rows,
            accounts (int)              : number of distinct accounts,
            snapshots (int)             : number of snapshot months,
            first_snapshot (str)        : first snapshot month,
            last_snapshot (str)         : last snapshot month,
            defaults (int)              : number of default rows,
            multi_end_accounts (int)    : accounts with more than one end month
        }
    """

    period = df[period_col]
    end_month = period.dt.year * 12 + period.dt.month + df[time_col]

    return {
        "rows": int(len(df)),
        "accounts": int(df[id_col].nunique()),
        "snapshots": int(period.nunique()),
        "first_snapshot": period.min().strftime("%Y-%m"),
        "last_snapshot": period.max().strftime("%Y-%m"),
        "defaults": int(df[event_col].sum()),
        "multi_end_accounts": int((end_month.groupby(df[id_col]).nunique() > 1).sum())
    }


def times_distribution(
    df: pd.DataFrame,
    time_col: str,
    event_col: str
) -> pd.DataFrame:

    """
    Count defaults and censored rows by 12-month band of times.

    Description:
        Bands are 1-12, 13-24 and so on, up to the last observed month.

    Args:
        df (pd.DataFrame)   : Training sample.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.

    Returns:
        pd.DataFrame: n_default, n_censored and share of rows per band.
    """

    start = (df[time_col] - 1) // 12 * 12 + 1
    table = df.groupby(start)[event_col].agg(["sum", "size"])
    table.index = [f"{k}-{k + 11}" for k in table.index]
    table.index.name = time_col

    return pd.DataFrame({
        "n_default": table["sum"],
        "n_censored": table["size"] - table["sum"],
        "share": table["size"] / len(df)
    })


def risk_table(
    df: pd.DataFrame,
    time_col: str,
    event_col: str
) -> pd.DataFrame:

    """
    Build the accounts at risk, defaults and censored counts per month.

    Description:
        A row is at risk in month k if it has not defaulted or been censored
        before k, i.e. times >= k. Covers every k from 1 to the last
        observed month, including months without any exit.

    Args:
        df (pd.DataFrame)   : Survival sample, one row per observation.
        time_col (str)      : Months from observation to default or censoring.
        event_col (str)     : Lifetime default flag column.

    Returns:
        pd.DataFrame: n_at_risk, n_default and n_censored indexed by k.
    """

    k = pd.RangeIndex(1, int(df[time_col].max()) + 1, name = "k")
    n_exit = df.groupby(time_col).size().reindex(k, fill_value = 0)
    n_default = df.groupby(time_col)[event_col].sum().reindex(k, fill_value = 0)

    return pd.DataFrame({
        "n_at_risk": n_exit[::-1].cumsum()[::-1],
        "n_default": n_default,
        "n_censored": n_exit - n_default
    })
