import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


def tlge_sf(
    t: np.ndarray,
    c: float,
    lam: float
) -> np.ndarray:

    """
    Two-parameter Topp-Leone Generalized Exponential (TL-GE) survival function.

    Description:
        The TL-GE distribution function is
            x(t) = (1 - exp(-lam * t)) ** alpha
            F(t) = (x(t) * (2 - x(t))) ** beta
        alpha and beta offset each other and cannot be identified separately
        from the data. This is the limit of F(t) as alpha goes to 0 with
        c = beta * alpha ** 2 held fixed:
            F(t) = exp(-c * ln(1 - exp(-lam * t)) ** 2)
            S(t) = 1 - F(t)

    Args:
        t (np.ndarray)  : Months after observation.
        c (float)       : Shape, equal to beta * alpha ** 2 in the limit.
        lam (float)     : Rate per month.

    Returns:
        np.ndarray: Survival probability at each t.
    """

    with np.errstate(divide = "ignore"):
        log_u = np.log(-np.expm1(-lam * np.asarray(t, dtype = float))) #Minus infinity at t = 0

    return -np.expm1(-c * log_u ** 2)


def tlge_loss(
    log_params: np.ndarray,
    k: np.ndarray,
    sf_km: np.ndarray,
    n_at_risk: np.ndarray
) -> float:

    """
    Mean squared error between TL-GE and Kaplan-Meier, weighted by accounts at risk.

    Description:
        sum(n_at_risk * (S_TLGE - S_KM) ** 2) / sum(n_at_risk)

    Args:
        log_params (np.ndarray) : ln c and ln lam.
        k (np.ndarray)          : Observed months.
        sf_km (np.ndarray)      : Kaplan-Meier survival at k.
        n_at_risk (np.ndarray)  : Accounts at risk at k.

    Returns:
        float: Weighted mean squared error.
    """

    c, lam = np.exp(log_params)
    error = tlge_sf(t = k, c = c, lam = lam) - sf_km

    return float(np.sum(n_at_risk * error ** 2) / np.sum(n_at_risk))


def tlge_fit(
    km: pd.DataFrame,
    log_bounds: dict,
    seed: int,
    edge_share: float = 0.01,
    max_widen: int = 5
) -> dict:

    """
    Fit the TL-GE curve to one Kaplan-Meier curve.

    Description:
        Minimises tlge_loss() over the log-parameters with differential
        evolution. If a parameter lands within edge_share of the bound width
        from an edge, that edge is moved by ln 10 and the fit is repeated,
        up to max_widen times.

    Args:
        km (pd.DataFrame)   : km_fit() output of one segment, indexed by k.
        log_bounds (dict)   : Lower and upper log bound per parameter.
        seed (int)          : Random seed of the optimiser.
        edge_share (float)  : Share of the bound width treated as the edge (Default: 0.01).
        max_widen (int)     : Maximum number of refits (Default: 5).

    Returns:
        dict: {
            c (float)               : fitted c,
            lam (float)             : fitted lam,
            wmse (float)            : weighted mean squared error,
            k_obs (int)             : last observed month,
            n_widen (int)           : number of times bounds were widened,
            inside_bounds (bool)    : all parameters away from the final edges,
            converged (bool)        : optimiser convergence flag
        }
    """

    bounds = np.array([log_bounds[name] for name in ["c", "lam"]], dtype = float)
    data = (km.index.to_numpy(), km["sf_km"].to_numpy(), km["n_at_risk"].to_numpy())

    for n_widen in range(max_widen + 1):
        result = differential_evolution(
            func = tlge_loss,
            bounds = bounds,
            args = data,
            seed = seed,
            polish = True,
            tol = 1e-8,
            maxiter = 5000
        )

        # Find parameters that sit on an edge of the bounds
        margin = edge_share * (bounds[:, 1] - bounds[:, 0])
        at_lower = result.x - bounds[:, 0] <= margin
        at_upper = bounds[:, 1] - result.x <= margin
        inside = not (at_lower.any() or at_upper.any())
        if inside or n_widen == max_widen:
            break

        # Widen only the edges that were reached
        bounds[at_lower, 0] -= np.log(10)
        bounds[at_upper, 1] += np.log(10)

    c, lam = np.exp(result.x)

    return {
        "c": float(c),
        "lam": float(lam),
        "wmse": float(result.fun),
        "k_obs": int(km.index.max()),
        "n_widen": int(n_widen),
        "inside_bounds": bool(inside),
        "converged": bool(result.success)
    }


def tlge_by_segment(
    km: pd.DataFrame,
    log_bounds: dict,
    seed: int
) -> pd.DataFrame:

    """
    Fit one TL-GE curve per segment.

    Description:
        Calls tlge_fit() on the Kaplan-Meier curve of each segment.

    Args:
        km (pd.DataFrame)   : km_by_segment() output.
        log_bounds (dict)   : Lower and upper log bound per parameter.
        seed (int)          : Random seed of the optimiser.

    Returns:
        pd.DataFrame: tlge_fit() output, one row per segment.
    """

    fits = {
        segment: tlge_fit(km = table.droplevel("segment"), log_bounds = log_bounds, seed = seed)
        for segment, table in km.groupby(level = "segment", sort = False)
    }
    params = pd.DataFrame.from_dict(fits, orient = "index")
    params.index.name = "segment"

    return params


def fit_summary(
    km: pd.DataFrame,
    params: pd.DataFrame,
    horizon: int
) -> pd.DataFrame:

    """
    Compare the fitted TL-GE curve with Kaplan-Meier per segment.

    Description:
        Reports the largest absolute gap and its month, the cumulative PD of
        both curves at 12 months and at the last observed month, and the
        TL-GE cumulative PD at the horizon.

    Args:
        km (pd.DataFrame)       : km_by_segment() output.
        params (pd.DataFrame)   : tlge_by_segment() output.
        horizon (int)           : Lifetime horizon in months.

    Returns:
        pd.DataFrame: One row per segment.
    """

    rows = {}
    for segment, fit in params.iterrows():
        sf_km = km.loc[segment, "sf_km"]
        shape = {name: fit[name] for name in ["c", "lam"]}
        sf = pd.Series(tlge_sf(t = sf_km.index.to_numpy(), **shape), index = sf_km.index)
        gap = (sf - sf_km).abs()
        rows[segment] = {
            "max_gap": float(gap.max()),
            "k_max_gap": int(gap.idxmax()),
            "pd_12_km": float(1 - sf_km.loc[12]),
            "pd_12_tlge": float(1 - sf.loc[12]),
            "pd_k_obs_km": float(1 - sf_km.iloc[-1]),
            "pd_k_obs_tlge": float(1 - sf.iloc[-1]),
            f"pd_{horizon}_tlge": float(1 - tlge_sf(t = np.array([horizon]), **shape)[0])
        }
    summary = pd.DataFrame.from_dict(rows, orient = "index").astype({"k_max_gap": int})
    summary.index.name = "segment"

    return summary
