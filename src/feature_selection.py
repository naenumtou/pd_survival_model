from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests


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
        A MEV passes if its coefficient has the expected sign and its HAC
        p-value stays below alpha after the Benjamini-Hochberg correction for
        the number of MEVs tested. explained is the share of the deviance of
        a constant multiplier that the MEV removes.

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
    table["pass"] = table["sign_ok"] & (table["q_value"] < alpha)

    return table.sort_values("explained", ascending = False)


def cluster_selection(
    x: pd.DataFrame,
    univariate: pd.DataFrame,
    min_corr: float,
    n_select: int
) -> pd.DataFrame:

    """
    Step 3: group similar MEVs and keep the best of each group.

    Description:
        Average-linkage clustering on 1 - |correlation|. Clusters are cut
        where the average absolute correlation falls below min_corr. The
        n_select MEVs with the highest explained share are kept per cluster.

    Args:
        x (pd.DataFrame)            : Standardised MEVs.
        univariate (pd.DataFrame)   : univariate_selection() output.
        min_corr (float)            : Average absolute correlation of the cut.
        n_select (int)              : MEVs kept per cluster.

    Returns:
        pd.DataFrame: Passed MEVs with cluster and selected flag.
    """

    table = univariate[univariate["pass"]].copy()
    if len(table) > 1:
        distance = (1 - x[table.index].corr().abs()).clip(lower = 0).to_numpy(copy = True)
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance, checks = False), method = "average")
        table["cluster"] = fcluster(tree, t = 1 - min_corr, criterion = "distance")
    else:
        table["cluster"] = 1
    table["selected"] = table.groupby("cluster")["explained"].rank(method = "first", ascending = False) <= n_select

    return table


def combination_selection(
    x: pd.DataFrame,
    clusters: pd.DataFrame,
    monthly: pd.DataFrame,
    max_mev: int,
    max_vif: float,
    hac_lags: int,
    alpha: float
) -> pd.DataFrame:

    """
    Step 4: fit every allowed combination of the selected MEVs.

    Description:
        A combination uses at most one MEV per cluster and per source MEV. It
        passes if every coefficient has the expected sign and a HAC p-value
        below alpha, and the largest VIF is below max_vif.

    Args:
        x (pd.DataFrame)            : Standardised MEVs.
        clusters (pd.DataFrame)     : cluster_selection() output.
        monthly (pd.DataFrame)      : monthly_default() output.
        max_mev (int)               : Largest number of MEVs per model.
        max_vif (float)             : VIF limit.
        hac_lags (int)              : Newey-West lags in months.
        alpha (float)               : Significance level.

    Returns:
        pd.DataFrame: One row per combination, highest explained share first.
    """

    pool = clusters[clusters["selected"]]
    actual, expected = monthly["actual"].to_numpy(dtype = float), monthly["expected"].to_numpy()
    null = poisson_deviance(actual = actual, fitted = expected * actual.sum() / expected.sum())
    cluster, source = pool["cluster"].to_dict(), pool["group"].to_dict()
    tables = []

    for size in range(1, max_mev + 1):
        members = [
            c for c in combinations(pool.index, size)
            if len({cluster[m] for m in c}) == size and len({source[m] for m in c}) == size
        ]
        if not members:
            continue
        position = np.array([x.columns.get_indexer(list(c)) for c in members])
        design = x.to_numpy()[:, position].transpose(1, 0, 2)
        fit = fit_batch(x = design, actual = actual, expected = expected, hac_lags = hac_lags)
        corr = design.transpose(0, 2, 1) @ design / (len(x) - 1) #MEVs are standardised
        vif = np.diagonal(np.linalg.inv(corr), axis1 = 1, axis2 = 2).max(axis = 1)
        sign = np.array([[pool.at[m, "sign"] for m in c] for c in members])
        sign_ok = ((sign == 0) | (np.sign(fit["coef"][:, 1:]) == sign)).all(axis = 1)
        tables.append(pd.DataFrame({
            "members": members,
            "n_mev": size,
            "intercept": fit["coef"][:, 0],
            "coef": [tuple(float(v) for v in c) for c in fit["coef"][:, 1:]],
            "max_p_value": fit["p_value"][:, 1:].max(axis = 1),
            "max_vif": vif,
            "explained": 1 - fit["deviance"] / null,
            "sign_ok": sign_ok
        }))

    table = pd.concat(tables, ignore_index = True)
    table["pass"] = table["sign_ok"] & (table["max_p_value"] < alpha) & (table["max_vif"] < max_vif)

    return table.sort_values("explained", ascending = False, ignore_index = True)


def oot_selection(
    x: pd.DataFrame,
    combos: pd.DataFrame,
    monthly: pd.DataFrame,
    train_months: int,
    test_months: int,
    hac_lags: int
) -> dict:

    """
    Step 5: refit on earlier months and predict later months.

    Description:
        The training window starts with train_months and grows by test_months.
        Each fold predicts the following months, up to test_months. The gain
        is 1 - deviance(model) / deviance(TTC) over all predicted months,
        where TTC uses expected defaults without any MEV. A combination
        passes if the gain is positive and no coefficient changes sign.

    Args:
        x (pd.DataFrame)        : Standardised MEVs.
        combos (pd.DataFrame)   : combination_selection() output.
        monthly (pd.DataFrame)  : monthly_default() output.
        train_months (int)      : Length of the first training window.
        test_months (int)       : Length of each test window.
        hac_lags (int)          : Newey-West lags in months.

    Returns:
        dict: {
            table (pd.DataFrame)        : passed combinations with OOT results,
            constant_gain (float)       : gain of a constant multiplier without MEV,
            folds (pd.DataFrame)        : first and last month of each test window
        }
    """

    actual, expected = monthly["actual"].to_numpy(dtype = float), monthly["expected"].to_numpy()
    n_month = len(monthly)
    starts = list(range(train_months, n_month, test_months))
    tests = [slice(s, min(s + test_months, n_month)) for s in starts]
    ttc = [float(poisson_deviance(actual = actual[w], fitted = expected[w])) for w in tests]
    constant = sum(
        float(poisson_deviance(actual = actual[w], fitted = expected[w] * actual[:w.start].sum() / expected[:w.start].sum()))
        for w in tests
    )
    tables = []

    for _, group in combos[combos["pass"]].groupby("n_mev"):
        position = np.array([x.columns.get_indexer(list(c)) for c in group["members"]])
        design = x.to_numpy()[:, position].transpose(1, 0, 2)
        full_sign = np.sign(np.array(group["coef"].tolist()))
        stable = np.ones(len(group), dtype = bool)
        fold_dev = []
        for window in tests:
            fit = fit_batch(
                x = design[:, :window.start],
                actual = actual[:window.start],
                expected = expected[:window.start],
                hac_lags = hac_lags
            )
            linear = fit["coef"][:, :1] + np.einsum("mtj,mj->mt", design[:, window], fit["coef"][:, 1:])
            fold_dev.append(poisson_deviance(actual = actual[window], fitted = expected[window] * np.exp(linear)))
            stable &= (np.sign(fit["coef"][:, 1:]) == full_sign).all(axis = 1)
        fold_dev = np.array(fold_dev)
        table = group.copy()
        table["oot_gain"] = 1 - fold_dev.sum(axis = 0) / sum(ttc)
        for i, dev in enumerate(fold_dev):
            table[f"gain_fold_{i + 1}"] = 1 - dev / ttc[i]
        table["worst_fold_gain"] = 1 - (fold_dev / np.array(ttc)[:, None]).max(axis = 0)
        table["sign_stable"] = stable
        tables.append(table)

    result = pd.concat(tables, ignore_index = True) if tables else combos.head(0).assign(oot_gain = [], sign_stable = [])
    result["oot_pass"] = (result["oot_gain"] > 0) & result["sign_stable"].astype(bool)

    return {
        "table": result.sort_values("oot_gain", ascending = False, ignore_index = True),
        "constant_gain": float(1 - constant / sum(ttc)),
        "folds": pd.DataFrame({
            "train_end": [monthly.index[w.start - 1] for w in tests],
            "test_start": [monthly.index[w.start] for w in tests],
            "test_end": [monthly.index[w.stop - 1] for w in tests]
        })
    }
