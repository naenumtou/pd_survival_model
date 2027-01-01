import numpy as np
import pandas as pd

from src.tlge import tlge_sf


def sf_to_term(
    sf: np.ndarray
) -> pd.DataFrame:

    """
    Convert a survival curve into PD measures per month.

    Description:
        With S(0) = 1 and S clipped at 1e-12 before division:
            h0(k)          = (S(k-1) - S(k)) / S(k-1)
            marginal_pd(k) = S(k-1) - S(k)
            cum_pd(k)      = 1 - S(k)

    Args:
        sf (np.ndarray) : Survival probability at k = 1, 2, ...

    Returns:
        pd.DataFrame: k, sf, h0, marginal_pd and cum_pd.
    """

    sf = np.clip(np.asarray(sf, dtype = float), 1e-12, 1)
    sf_prev = np.r_[1.0, sf[:-1]]

    return pd.DataFrame({
        "k": np.arange(1, len(sf) + 1),
        "sf": sf,
        "h0": (sf_prev - sf) / sf_prev,
        "marginal_pd": sf_prev - sf,
        "cum_pd": 1 - sf
    })


def term_structure(
    params: pd.DataFrame,
    horizon: int
) -> pd.DataFrame:

    """
    Build the base PD term structure per segment from the TL-GE curves.

    Description:
        Evaluates the fitted survival curve at k = 1 to horizon and applies
        sf_to_term().

    Args:
        params (pd.DataFrame)   : tlge_by_segment() output.
        horizon (int)           : Lifetime horizon in months.

    Returns:
        pd.DataFrame: segment, k, sf, h0, marginal_pd and cum_pd.
    """

    k = np.arange(1, horizon + 1)
    tables = {
        segment: sf_to_term(sf = tlge_sf(t = k, c = fit["c"], lam = fit["lam"]))
        for segment, fit in params.iterrows()
    }

    return pd.concat(tables, names = ["segment", None]).reset_index(level = "segment").reset_index(drop = True)


def term_summary(
    term: pd.DataFrame,
    params: pd.DataFrame,
    horizon: int
) -> pd.DataFrame:

    """
    Summarise 12-month PD, lifetime PD and the extrapolated share.

    Description:
        Extrapolation share = (S(K_obs) - S(horizon)) / (1 - S(horizon)), the
        part of lifetime PD that falls after the last observed month.

    Args:
        term (pd.DataFrame)     : term_structure() output.
        params (pd.DataFrame)   : tlge_by_segment() output.
        horizon (int)           : Lifetime horizon in months.

    Returns:
        pd.DataFrame: pd_12m, pd_lifetime, k_obs and extrapolation_share per segment.
    """

    cum_pd = term.pivot(index = "segment", columns = "k", values = "cum_pd").loc[params.index]
    pd_k_obs = pd.Series({s: cum_pd.loc[s, k] for s, k in params["k_obs"].items()})

    return pd.DataFrame({
        "pd_12m": cum_pd[12],
        "pd_lifetime": cum_pd[horizon],
        "k_obs": params["k_obs"],
        "extrapolation_share": (cum_pd[horizon] - pd_k_obs) / cum_pd[horizon]
    })
