import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests
from varclushi_opt import VarClusHi_Opt


def poisson_deviance(
    actual: np.ndarray,
    fitted: np.ndarray
) -> np.ndarray:

    """
    Poisson deviance between actual and fitted defaults.

    Description:
        2 * sum(actual * ln(actual / fitted) - (actual - fitted)) over the
        last axis. Lower is better.

    Args:
        actual (np.ndarray)     : Actual defaults per month.
        fitted (np.ndarray)     : Fitted defaults per month.

    Returns:
        np.ndarray: Deviance per model.
    """

    ratio = np.where(actual > 0, actual, 1) / np.where(actual > 0, fitted, 1)

    return 2 * np.sum(actual * np.log(ratio) - (actual - fitted), axis = -1)


def fit_batch(
    x: np.ndarray,
    actual: np.ndarray,
    expected: np.ndarray,
    hac_lags: int,
    max_iter: int = 50
) -> dict:

    """
    Fit many monthly proportional hazards models at once.

    Description:
        Each model is actual ~ Poisson(expected * exp(b0 + x * b)), fitted by
        Newton's method. Expected defaults carry the TTC baseline h0, which
        stays fixed. Within a month every cell shares the same MEV, so the
        monthly totals give the same coefficients as the cell-level Poisson
        fit. Standard errors are Newey-West (HAC) over months.

    Args:
        x (np.ndarray)          : MEVs, models x months x variables.
        actual (np.ndarray)     : Actual defaults per month.
        expected (np.ndarray)   : Expected defaults per month under TTC.
        hac_lags (int)          : Newey-West lags in months.
        max_iter (int)          : Maximum Newton iterations (Default: 50).

    Returns:
        dict: {
            coef (np.ndarray)       : intercept and coefficients per model,
            p_value (np.ndarray)    : two-sided HAC p-values per model,
            deviance (np.ndarray)   : Poisson deviance per model
        }
    """

    n_model, n_month, n_var = x.shape
    design = np.concatenate([np.ones((n_model, n_month, 1)), x], axis = 2)
    coef = np.zeros((n_model, n_var + 1))
    coef[:, 0] = np.log(actual.sum() / expected.sum())

    # Newton iterations
    transposed = design.transpose(0, 2, 1)
    for _ in range(max_iter):
        fitted = expected * np.exp((design @ coef[..., None])[..., 0])
        score = transposed @ (actual - fitted)[..., None]
        step = np.linalg.solve(transposed @ (design * fitted[..., None]), score)[..., 0]
        coef += step
        if np.abs(step).max() < 1e-10:
            break
    fitted = expected * np.exp((design @ coef[..., None])[..., 0])
    bread = np.linalg.inv(transposed @ (design * fitted[..., None]))

    # Newey-West covariance
    moment = design * (actual - fitted)[..., None]
    meat = moment.transpose(0, 2, 1) @ moment
    for lag in range(1, hac_lags + 1):
        gamma = moment[:, lag:].transpose(0, 2, 1) @ moment[:, :-lag]
        meat += (1 - lag / (hac_lags + 1)) * (gamma + gamma.transpose(0, 2, 1))
    df = n_month - n_var - 1
    variance = np.diagonal(bread @ meat @ bread, axis1 = 1, axis2 = 2) * n_month / df
    p_value = 2 * student_t.sf(np.abs(coef) / np.sqrt(variance), df)

    return {
        "coef": coef,
        "p_value": p_value,
        "deviance": poisson_deviance(actual = actual, fitted = fitted)
    }


def standardise(
    data: pd.DataFrame,
    months: pd.Index
) -> pd.DataFrame:

    """
    Standardise the MEVs over the modelling months.

    Description:
        Keeps the series that are complete and not constant over the months,
        then subtracts the mean and divides by the standard deviation.

    Args:
        data (pd.DataFrame)     : Transformed MEVs.
        months (pd.Index)       : Modelling months.

    Returns:
        pd.DataFrame: Standardised MEVs over the modelling months.
    """

    x = data.reindex(months).replace([np.inf, -np.inf], np.nan).dropna(axis = 1)
    x = x.loc[:, x.std() > 1e-12]

    return (x - x.mean()) / x.std()


def univariate_selection(
    x: pd.DataFrame,
    info: pd.DataFrame,
    monthly: pd.DataFrame,
    hac_lags: int,
    alpha: float
) -> pd.DataFrame:

    """
    Step 2: test every MEV on its own.

    Description:
        A MEV passes if it meets every rule:
            1. The coefficient has the expected sign.
            2. The HAC p-value stays below alpha after the Benjamini-Hochberg
               correction for the number of MEVs tested (q_value).
            3. Trend check: refitted together with a linear time trend, the
               MEV keeps the sign of its coefficient and a HAC p-value below
               alpha. This removes MEVs that only share the trend of A/E. The
               time trend is not used in any later step.
        explained is the share of the deviance of a constant multiplier that
        the MEV removes, without the time trend.

    Args:
        x (pd.DataFrame)        : Standardised MEVs.
        info (pd.DataFrame)     : Source MEV and expected sign per series.
        monthly (pd.DataFrame)  : monthly_default() output.
        hac_lags (int)          : Newey-West lags in months.
        alpha (float)           : Significance level after correction.

    Returns:
        pd.DataFrame: One row per MEV, highest explained share first.
    """

    actual, expected = monthly["actual"].to_numpy(dtype = float), monthly["expected"].to_numpy()
    fit = fit_batch(x = x.to_numpy().T[..., None], actual = actual, expected = expected, hac_lags = hac_lags)
    null = poisson_deviance(actual = actual, fitted = expected * actual.sum() / expected.sum())

    table = info.loc[x.columns].copy()
    table["coef"] = fit["coef"][:, 1]
    table["p_value"] = fit["p_value"][:, 1]
    table["q_value"] = multipletests(table["p_value"], method = "fdr_bh")[1]
    table["explained"] = 1 - fit["deviance"] / null
    table["sign_ok"] = (table["sign"] == 0) | (np.sign(table["coef"]) == table["sign"])

    # Trend check
    trend = np.arange(len(x), dtype = float)
    trend = np.broadcast_to((trend - trend.mean()) / trend.std(ddof = 1), x.shape[::-1])
    with_trend = fit_batch(
        x = np.stack([x.to_numpy().T, trend], axis = 2),
        actual = actual,
        expected = expected,
        hac_lags = hac_lags
    )
    table["trend_coef"] = with_trend["coef"][:, 1]
    table["trend_p_value"] = with_trend["p_value"][:, 1]
    table["trend_ok"] = (np.sign(table["trend_coef"]) == np.sign(table["coef"])) & (table["trend_p_value"] < alpha)
    table["pass"] = table["sign_ok"] & (table["q_value"] < alpha) & table["trend_ok"]

    return table.sort_values("explained", ascending = False)


def cluster_selection(
    x: pd.DataFrame,
    univariate: pd.DataFrame,
    n_select: int
) -> pd.DataFrame:

    """
    Step 3: group similar MEVs and keep the best of each group.

    Description:
        Same variable clustering as multivariate_selection() in
        pd_cohort_model. A cluster is split while its second eigenvalue is
        above 1. A MEV is selected if it is among the n_select lowest
        RS_Ratio or the n_select highest explained share of its cluster, so
        a cluster keeps up to 2 * n_select MEVs. explained replaces the
        R-Square of pd_cohort_model.

    Args:
        x (pd.DataFrame)            : Standardised MEVs.
        univariate (pd.DataFrame)   : univariate_selection() output.
        n_select (int)              : MEVs kept per cluster and rule.

    Returns:
        pd.DataFrame: Passed MEVs with cluster, RS_Own, RS_NC, RS_Ratio and
            selected flag.
    """

    table = univariate[univariate["pass"]].copy()
    model = VarClusHi_Opt(x[table.index], maxeigval2 = 1, maxclus = None)
    model.varclus()
    table = table.join(model.rsquare.set_index("Variable")).rename(columns = {"Cluster": "cluster"})
    table["cluster"] += 1 #Cluster number starts from 1

    groups = table.groupby("cluster")
    ratio_rank = groups["RS_Ratio"].rank(method = "first", ascending = True)
    explained_rank = groups["explained"].rank(method = "first", ascending = False)
    table["selected"] = (ratio_rank <= n_select) | (explained_rank <= n_select)

    return table


def get_combinations(
    clusters: pd.DataFrame,
    n_mev: int
) -> list:

    """
    Step 4: list every allowed combination of the selected MEVs.

    Description:
        Same rules and search as get_combinations() in pd_cohort_model. A
        combination must not contain two MEVs from the same cluster or from
        the same source MEV.

    Args:
        clusters (pd.DataFrame)     : cluster_selection() output.
        n_mev (int)                 : Number of MEVs per combination.

    Returns:
        list: Combinations, each a tuple of MEV names.
    """

    pool = clusters[clusters["selected"]]
    data = list(zip(pool.index, pool["cluster"], pool["group"]))
    results = []

    def search(
        start: int,
        members: tuple,
        used_clusters: frozenset,
        used_groups: frozenset
    ) -> None:

        """
        Extend a combination with the MEVs that come after it.

        Description:
            Stops when the combination has n_mev members and adds it to
            results.

        Args:
            start (int)                 : Position of the next MEV to try.
            members (tuple)             : MEVs taken so far.
            used_clusters (frozenset)   : Clusters taken so far.
            used_groups (frozenset)     : Source MEVs taken so far.

        Returns:
            None: Results are collected in the outer list.
        """

        if len(members) == n_mev:
            results.append(members)
            return
        for i in range(start, len(data)):
            name, cluster, group = data[i]
            if cluster not in used_clusters and group not in used_groups:
                search(i + 1, members + (name,), used_clusters | {cluster}, used_groups | {group})

    search(0, (), frozenset(), frozenset())

    return results
