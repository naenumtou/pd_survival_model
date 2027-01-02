import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import f as f_dist, t as student_t
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller


def prepare_cox_data(
    cells: pd.DataFrame,
    months: pd.Index,
    period_col: str,
    segment_col: str
) -> pd.DataFrame:

    """
    Prepare the cell table as input of the Cox PH model.

    Description:
        Adds the calendar month of each cell (snapshot month plus k) and the
        conditional TTC PD h0 = expected / n_at_risk. Keeps the cells that
        fall in the modelling months.

    Args:
        cells (pd.DataFrame)    : cell_table() output.
        months (pd.Index)       : Modelling months.
        period_col (str)        : Snapshot month column.
        segment_col (str)       : Segment column.

    Returns:
        pd.DataFrame: Segment, snapshot, k, Date, n_at_risk, n_default and h0.
    """

    data = cells.loc[cells["n_at_risk"] > 0, [segment_col, period_col, "k", "n_at_risk", "n_default"]].copy()
    month = data[period_col].dt.to_period("M").astype("int64") + data["k"]
    data.insert(3, "Date", pd.PeriodIndex.from_ordinals(month, freq = "M").to_timestamp("M").normalize())
    data["h0"] = cells["expected"] / cells["n_at_risk"]

    return data[data["Date"].isin(months)].reset_index(drop = True)


def _cell_score(
    eta: np.ndarray,
    cox: dict
) -> dict:

    """
    Score and information of each cell.

    Description:
        The model is h = 1 - (1 - h0) ** exp(eta) with binomial defaults.
        Derivatives are taken with respect to eta.

    Args:
        eta (np.ndarray)    : Linear predictor per cell.
        cox (dict)          : Arrays from _cox_arrays().

    Returns:
        dict: {
            score (np.ndarray)      : first derivative per cell,
            weight (np.ndarray)     : expected information per cell
        }
    """

    hazard = cox["h0"] * np.exp(eta)
    growth = np.expm1(hazard)
    survive = cox["n"] - cox["y"]

    return {
        "score": cox["y"] * hazard / growth - survive * hazard,
        "weight": cox["n"] * hazard ** 2 / growth
    }


def _fit(
    design: np.ndarray,
    group: np.ndarray,
    cox: dict,
    start: np.ndarray,
    max_iter: int = 50
) -> dict:

    """
    Fit one Cox PH model by Fisher scoring.

    Description:
        Cells with the same covariates form a group, so the design has one
        row per group. This gives the same estimates as the cell-level fit.

    Args:
        design (np.ndarray)     : Covariates, groups x parameters.
        group (np.ndarray)      : Group position of each cell.
        cox (dict)              : Arrays from _cox_arrays().
        start (np.ndarray)      : Starting values.
        max_iter (int)          : Maximum iterations (Default: 50).

    Returns:
        dict: {
            coef (np.ndarray)       : estimates,
            score (np.ndarray)      : score per group,
            weight (np.ndarray)     : information per group,
            loglik (float)          : log-likelihood
        }
    """

    coef = np.array(start, dtype = float)
    for _ in range(max_iter):
        part = _cell_score(eta = (design @ coef)[group], cox = cox)
        score = np.bincount(group, part["score"], len(design))
        weight = np.bincount(group, part["weight"], len(design))
        step = np.linalg.solve(design.T @ (design * weight[:, None]), design.T @ score)
        if np.abs(step).max() < 1e-7:
            break
        coef += step

    hazard = cox["h0"] * np.exp((design @ coef)[group])
    loglik = float(np.sum(cox["y"] * np.log(-np.expm1(-hazard)) - (cox["n"] - cox["y"]) * hazard))

    return {"coef": coef, "score": score, "weight": weight, "loglik": loglik}


def _hac(
    moment: np.ndarray,
    lags: int
) -> np.ndarray:

    """
    Newey-West covariance of monthly score contributions.

    Description:
        Months are the last but one axis, so several models can be passed at
        once. Cells of a month are summed before, which also allows for
        correlation between all cells of a month.

    Args:
        moment (np.ndarray)     : Score per month, (... x) months x parameters.
        lags (int)              : Newey-West lags in months.

    Returns:
        np.ndarray: Covariance of the summed score.
    """

    total = np.swapaxes(moment, -1, -2) @ moment
    for lag in range(1, lags + 1):
        gamma = np.swapaxes(moment[..., lag:, :], -1, -2) @ moment[..., :-lag, :]
        total = total + (1 - lag / (lags + 1)) * (gamma + np.swapaxes(gamma, -1, -2))

    return total


def _score_test(
    design: np.ndarray,
    added: np.ndarray,
    fit: dict,
    month: np.ndarray,
    flips: np.ndarray
) -> float:

    """
    Score test of variables added to a fitted model, with bootstrap p-value.

    Description:
        Tests that every added variable has a zero coefficient, without
        fitting the larger model. The p-value comes from a wild bootstrap:
        the monthly scores change sign at random in blocks of months. The
        usual chi-square p-value is not used, because 70 months are too few
        for it when several variables are tested at once.

    Args:
        design (np.ndarray)     : Covariates of the fitted model.
        added (np.ndarray)      : Added variables, groups x variables.
        fit (dict)              : _fit() output of the fitted model.
        month (np.ndarray)      : Month position of each group.
        flips (np.ndarray)      : Random signs, draws x months.

    Returns:
        float: p-value.
    """

    weighted = design * fit["weight"][:, None]
    residual = added - design @ np.linalg.solve(design.T @ weighted, weighted.T @ added)
    score = residual * fit["score"][:, None]
    moment = np.column_stack([np.bincount(month, score[:, j], flips.shape[1]) for j in range(score.shape[1])])
    inverse = np.linalg.inv(moment.T @ moment)
    total = np.vstack([moment.sum(axis = 0), flips @ moment])
    statistic = np.einsum("bi,ij,bj->b", total, inverse, total)

    return float((1 + np.sum(statistic[1:] >= statistic[0])) / len(statistic))


def _breusch_godfrey(
    design: np.ndarray,
    fit: dict,
    lags: int
) -> float:

    """
    Breusch-Godfrey test on the monthly residuals of a Cox PH model.

    Description:
        Regresses the monthly Pearson residual on the weighted covariates of
        the model and its own lags. Lags before the first month are zero. The
        F version is used because the sample has few months.

    Args:
        design (np.ndarray)     : Covariates per month.
        fit (dict)              : _fit() output.
        lags (int)              : Number of residual lags.

    Returns:
        float: p-value of all lags being zero.
    """

    root = np.sqrt(fit["weight"])
    residual = fit["score"] / root
    lagged = np.column_stack([np.r_[np.zeros(lag), residual[:-lag]] for lag in range(1, lags + 1)])
    small = design * root[:, None]
    full = np.column_stack([small, lagged])
    rss_small, rss_full = (
        float(np.sum((residual - z @ np.linalg.lstsq(z, residual, rcond = None)[0]) ** 2)) for z in (small, full)
    )
    df = len(residual) - full.shape[1]

    return float(f_dist.sf((rss_small - rss_full) / lags / (rss_full / df), lags, df))


def _month_curves(
    cox: dict,
    n_month: int
) -> dict:

    """
    Tabulate the monthly score and information as functions of eta.

    Description:
        All cells of a month share the same eta, so the score of a month
        depends on one number only. The table makes the leave-one-month-out
        refits fast. Values between grid points are interpolated linearly.

    Args:
        cox (dict)          : Arrays from _cox_arrays().
        n_month (int)       : Number of months.

    Returns:
        dict: {
            low (float)             : first grid point,
            step (float)            : distance between grid points,
            score (np.ndarray)      : score, grid points x months,
            weight (np.ndarray)     : information, grid points x months
        }
    """

    grid = np.linspace(-3, 3, 1201)
    parts = [_cell_score(eta = np.full(len(cox["y"]), eta), cox = cox) for eta in grid]

    return {
        "low": float(grid[0]),
        "step": float(grid[1] - grid[0]),
        "score": np.array([np.bincount(cox["month"], part["score"], n_month) for part in parts]),
        "weight": np.array([np.bincount(cox["month"], part["weight"], n_month) for part in parts])
    }


def _leave_one_month_out(
    design: np.ndarray,
    fit: dict,
    curves: dict,
    lags: int
) -> dict:

    """
    Refit the model without each month in turn.

    Description:
        Removes all cells of one calendar month and fits the model again on
        the other months. h0 and the MEVs stay as they are.

    Args:
        design (np.ndarray)     : Covariates per month, intercept first.
        fit (dict)              : _fit() output.
        curves (dict)           : _month_curves() output.
        lags (int)              : Newey-West lags in months.

    Returns:
        dict: {
            coef (np.ndarray)       : estimates, months x parameters,
            p_value (np.ndarray)    : HAC p-values, months x parameters
        }
    """

    n_month, n_par = design.shape
    keep = 1 - np.eye(n_month)
    column = np.arange(n_month)
    coef = np.tile(fit["coef"], (n_month, 1))
    for _ in range(20):
        position = (np.clip(coef @ design.T, -2.99, 2.99) - curves["low"]) / curves["step"]
        lower = position.astype(int)
        share = position - lower
        score, weight = (
            keep * ((1 - share) * curves[c][lower, column] + share * curves[c][lower + 1, column]) for c in ("score", "weight")
        )
        bread = np.linalg.inv(np.einsum("tm,mi,mj->tij", weight, design, design, optimize = True))
        step = np.einsum("tij,tj->ti", bread, score @ design)
        if np.abs(step).max() < 1e-6:
            break
        coef += step
    df = n_month - 1 - n_par
    covariance = bread @ _hac(moment = score[..., None] * design, lags = lags) @ bread * (n_month - 1) / df
    error = np.sqrt(np.diagonal(covariance, axis1 = 1, axis2 = 2))

    return {"coef": coef, "p_value": 2 * student_t.sf(np.abs(coef) / error, df)}


def _cox_arrays(
    data: pd.DataFrame,
    months: pd.Index,
    segment_col: str,
    block: int,
    n_boot: int,
    seed: int
) -> dict:

    """
    Convert the Cox input to arrays shared by all models.

    Description:
        Also groups the cells by k x month and by segment x month for the two
        proportional hazards tests, and computes the log-likelihoods of the
        constant multiplier and of a free multiplier per month.

    Args:
        data (pd.DataFrame)     : prepare_cox_data() output.
        months (pd.Index)       : Modelling months.
        segment_col (str)       : Segment column.
        block (int)             : Months per block of the wild bootstrap.
        n_boot (int)            : Bootstrap draws.
        seed (int)              : Random seed.

    Returns:
        dict: Cell arrays, group positions, log-likelihoods, monthly curves
            and bootstrap signs.
    """

    month = months.get_indexer(data["Date"])
    cox = {
        "n": data["n_at_risk"].to_numpy(dtype = float),
        "y": data["n_default"].to_numpy(dtype = float),
        "h0": -np.log1p(-data["h0"].to_numpy()), #Cumulative hazard of one month
        "month": month
    }
    k = data["k"].to_numpy()
    segment = pd.factorize(data[segment_col], sort = True)[0]
    for name, value in {"k": k, "segment": segment}.items():
        unique, group = np.unique(np.column_stack([value, month]), axis = 0, return_inverse = True)
        cox[name] = {"value": unique[:, 0], "month": unique[:, 1], "group": group.ravel()}
    cox["log_k"] = np.log(cox["k"]["value"]) - np.average(np.log(k), weights = cox["y"])
    cox["dummy"] = (cox["segment"]["value"][:, None] == np.arange(1, segment.max() + 1)).astype(float)
    cox["null"] = _fit(design = np.ones((len(months), 1)), group = month, cox = cox, start = [0])["loglik"]
    cox["monthly"] = _fit(design = np.eye(len(months)), group = month, cox = cox, start = np.zeros(len(months)))["loglik"]

    cox["curves"] = _month_curves(cox = cox, n_month = len(months))

    # Random signs of the wild bootstrap, one sign per block of months
    n_block = int(np.ceil(len(months) / block))
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size = (n_boot, n_block))
    cox["flips"] = np.repeat(signs, block, axis = 1)[:, :len(months)]

    return cox


def _run_model(
    name: str,
    members: tuple,
    z: np.ndarray,
    cox: dict,
    hac_lags: int,
    bg_lags: int
) -> pd.DataFrame:

    """
    Fit one combination and run every test.

    Description:
        See run_cox_models() for the model and the tests.

    Args:
        name (str)          : Model name.
        members (tuple)     : MEV names.
        z (np.ndarray)      : Standardised MEVs of the model, months x MEVs.
        cox (dict)          : Arrays from _cox_arrays().
        hac_lags (int)      : Newey-West lags in months.
        bg_lags (int)       : Breusch-Godfrey lags in months.

    Returns:
        pd.DataFrame: One row per variable, intercept first.
    """

    n_month, n_mev = z.shape
    ones = np.ones((n_month, 1))
    design = np.column_stack([ones, z])
    fit = _fit(design = design, group = cox["month"], cox = cox, start = np.zeros(n_mev + 1))
    bread = np.linalg.inv(design.T @ (design * fit["weight"][:, None]))
    df = n_month - n_mev - 1
    covariance = bread @ _hac(moment = design * fit["score"][:, None], lags = hac_lags) @ bread * n_month / df
    error = np.sqrt(np.diag(covariance))

    # Linearity
    index = z @ fit["coef"][1:]
    linearity = _score_test(
        design = design, added = ((index - index.mean()) ** 2)[:, None], fit = fit,
        month = np.arange(n_month), flips = cox["flips"]
    )

    # Proportional hazards over k, with the main effect of log(k) in the model
    group = cox["k"]
    base = np.column_stack([design[group["month"]], cox["log_k"]])
    ph_k = _score_test(
        design = base, added = z[group["month"]] * cox["log_k"][:, None],
        fit = _fit(design = base, group = group["group"], cox = cox, start = np.r_[fit["coef"], 0]),
        month = group["month"], flips = cox["flips"]
    )

    # Proportional hazards over segments, with the main effect of segment in the model
    group = cox["segment"]
    base = np.column_stack([design[group["month"]], cox["dummy"]])
    ph_segment = _score_test(
        design = base, added = index[group["month"]][:, None] * cox["dummy"],
        fit = _fit(design = base, group = group["group"], cox = cox, start = np.r_[fit["coef"], np.zeros(cox["dummy"].shape[1])]),
        month = group["month"], flips = cox["flips"]
    )

    # Stationary residuals, Engle-Granger p-value as in pd_cohort_model
    residual = fit["score"] / np.sqrt(fit["weight"])
    adf = adfuller(residual, regression = "n", autolag = "AIC", result_object = False)[0]

    loo = _leave_one_month_out(design = design, fit = fit, curves = cox["curves"], lags = hac_lags)
    same_sign = (np.sign(loo["coef"]) == np.sign(fit["coef"])).all(axis = 0)

    return pd.DataFrame({
        "model_name": name,
        "model_member": np.arange(1, n_mev + 2),
        "variable": ["const", *members],
        "coefficient": fit["coef"],
        "hac_p_value": 2 * student_t.sf(np.abs(fit["coef"]) / error, df),
        "vif": np.r_[0, np.diag(np.linalg.inv(np.atleast_2d(np.corrcoef(z, rowvar = False))))],
        "explained": (fit["loglik"] - cox["null"]) / (cox["monthly"] - cox["null"]),
        "ph_k": ph_k,
        "ph_segment": ph_segment,
        "linearity": linearity,
        "autocorrelation": _breusch_godfrey(design = design, fit = fit, lags = bg_lags),
        "stationary": float(mackinnonp(adf, regression = "c", N = n_mev + 1)),
        "loo_same_sign": same_sign,
        "loo_max_p_value": loo["p_value"].max(axis = 0),
        "loo_max_change": np.abs(loo["coef"] - fit["coef"]).max(axis = 0)
    })


def run_cox_models(
    data: pd.DataFrame,
    x: pd.DataFrame,
    combos: dict,
    mev_sign: pd.Series,
    segment_col: str,
    hac_lags: int,
    bg_lags: int,
    n_boot: int,
    seed: int,
    n_jobs: int = -1
) -> pd.DataFrame:

    """
    Fit every combination with the Cox PH model and test its assumptions.

    Description:
        Discrete-time Cox proportional hazards on the cell table, with the TTC
        baseline h0 fixed:
            h(segment, k, t) = 1 - (1 - h0(segment, k)) ** exp(b0 + b * x(t))
        Every combination is fitted and tested, none is dropped here. Standard
        errors are Newey-West over calendar months. Tests:
            ph_k            : MEV x log(k), joint score test.
            ph_segment      : fitted MEV effect x segment, joint score test.
            linearity       : squared MEV effect, score test.
            autocorrelation : Breusch-Godfrey on monthly residuals.
            stationary      : Engle-Granger on monthly residuals.
            loo_...         : each calendar month left out in turn.
        The score tests use a wild bootstrap in blocks of hac_lags months.
        explained is the gain in log-likelihood over a constant multiplier, as
        a share of the gain of a free multiplier per month.

    Args:
        data (pd.DataFrame)     : prepare_cox_data() output.
        x (pd.DataFrame)        : Standardised MEVs.
        combos (dict)           : Number of MEVs to get_combinations() output.
        mev_sign (pd.Series)    : Expected sign per MEV.
        segment_col (str)       : Segment column.
        hac_lags (int)          : Newey-West lags in months.
        bg_lags (int)           : Breusch-Godfrey lags in months.
        n_boot (int)            : Bootstrap draws of the score tests.
        seed (int)              : Random seed.
        n_jobs (int)            : Parallel jobs (Default: -1, all cores).

    Returns:
        pd.DataFrame: One row per model and variable.
    """

    cox = _cox_arrays(data = data, months = x.index, segment_col = segment_col, block = hac_lags, n_boot = n_boot, seed = seed)
    models = [(f"MODEL_{i + 1}", m) for i, m in enumerate(m for c in combos.values() for m in c)]

    def run_chunk(
        chunk: list
    ) -> list:

        """
        Run a list of models in one job.

        Description:
            The shared arrays are sent once per chunk, not once per model.

        Args:
            chunk (list)    : Model names and members.

        Returns:
            list: _run_model() output per model.
        """

        return [
            _run_model(name = n, members = m, z = x[list(m)].to_numpy(), cox = cox, hac_lags = hac_lags, bg_lags = bg_lags)
            for n, m in chunk
        ]

    chunks = [models[i:i + 200] for i in range(0, len(models), 200)]
    results = Parallel(n_jobs = n_jobs)(delayed(run_chunk)(c) for c in chunks)
    summary = pd.concat([table for chunk in results for table in chunk], ignore_index = True)
    summary["sign"] = summary["variable"].map(mev_sign).fillna(0).astype(int) #0 for the intercept

    return summary


def assumption_mask(
    summary: pd.DataFrame,
    threshold: dict
) -> pd.DataFrame:

    """
    Check every criterion for every model.

    Description:
        A model passes a criterion only if all of its MEVs pass. The
        intercept is not tested, it only sets the average level.

    Args:
        summary (pd.DataFrame)  : run_cox_models() output.
        threshold (dict)        : Limit per criterion.

    Returns:
        pd.DataFrame: One row per model and one boolean column per criterion.
    """

    mev = summary[summary["variable"] != "const"]
    checks = pd.DataFrame({
        "expected_sign": (mev["sign"] == 0) | (np.sign(mev["coefficient"]) == mev["sign"]),
        "p_value": mev["hac_p_value"] < threshold["p_value"],
        "vif": mev["vif"] < threshold["vif"],
        "ph_k": mev["ph_k"] > threshold["ph_k"],
        "ph_segment": mev["ph_segment"] > threshold["ph_segment"],
        "linearity": mev["linearity"] > threshold["linearity"],
        "autocorrelation": mev["autocorrelation"] > threshold["autocorrelation"],
        "stationary": mev["stationary"] <= threshold["stationary"],
        "leave_one_month_out": mev["loo_same_sign"] & (mev["loo_max_p_value"] < threshold["p_value"])
    })

    return checks.groupby(mev["model_name"], sort = False).all()


def assumption_summary(
    mask: pd.DataFrame
) -> pd.DataFrame:

    """
    Count the models that pass each criterion.

    Description:
        passed counts each criterion on its own. remaining counts the models
        that pass the criterion and all criteria above it.

    Args:
        mask (pd.DataFrame)     : assumption_mask() output.

    Returns:
        pd.DataFrame: passed, failed and remaining per criterion.
    """

    return pd.DataFrame({
        "passed": mask.sum(),
        "failed": (~mask).sum(),
        "remaining": mask.cummin(axis = 1).sum()
    }).rename_axis("criterion")


def select_models(
    summary: pd.DataFrame,
    mask: pd.DataFrame
) -> pd.DataFrame:

    """
    Keep the models that pass every criterion.

    Description:
        Same role as select_models() in pd_cohort_model.

    Args:
        summary (pd.DataFrame)  : run_cox_models() output.
        mask (pd.DataFrame)     : assumption_mask() output or some of its columns.

    Returns:
        pd.DataFrame: Rows of the passed models, highest explained share first.
    """

    passed = mask.index[mask.all(axis = 1)]

    return summary[summary["model_name"].isin(passed)].sort_values(
        ["explained", "model_name", "model_member"], ascending = [False, True, True]
    )


def model_objects(
    candidates: pd.DataFrame,
    data: pd.DataFrame,
    months: pd.Index
) -> dict:

    """
    Collect everything needed to apply the candidate models.

    Description:
        The coefficients belong to standardised MEVs, so the mean and standard
        deviation of the modelling months are stored with them. Only plain
        Python types are used, so the file can be read without this project.

    Args:
        candidates (pd.DataFrame)   : select_models() output.
        data (pd.DataFrame)         : Transformed MEVs, not standardised.
        months (pd.Index)           : Modelling months.

    Returns:
        dict: Model name to {
            members (list)          : MEV names,
            intercept (float)       : intercept,
            coefficient (dict)      : coefficient per standardised MEV,
            mean (dict)             : mean per MEV,
            std (dict)              : standard deviation per MEV,
            explained (float)       : explained share
        }
    """

    objects = {}
    for name, group in candidates.groupby("model_name", sort = False):
        table = group.set_index("variable")
        members = [v for v in table.index if v != "const"]
        sample = data.loc[months, members]
        objects[name] = {
            "members": members,
            "intercept": float(table.at["const", "coefficient"]),
            "coefficient": {m: float(table.at[m, "coefficient"]) for m in members},
            "mean": {m: float(sample[m].mean()) for m in members},
            "std": {m: float(sample[m].std()) for m in members},
            "explained": float(table["explained"].iloc[0])
        }

    return objects


def predict_multiplier(
    model: dict,
    data: pd.DataFrame
) -> pd.Series:

    """
    Hazard multiplier of a model for each month.

    Description:
        exp(intercept + coefficient * standardised MEV). The forward-looking
        conditional PD is 1 - (1 - h0) ** multiplier.

    Args:
        model (dict)            : One model of model_objects().
        data (pd.DataFrame)     : Transformed MEVs, not standardised.

    Returns:
        pd.Series: Multiplier per month.
    """

    members = model["members"]
    z = (data[members] - pd.Series(model["mean"])) / pd.Series(model["std"])

    return np.exp(model["intercept"] + z @ pd.Series(model["coefficient"])).rename("multiplier")


def backtest_model(
    data: pd.DataFrame,
    multiplier: pd.Series
) -> pd.DataFrame:

    """
    Actual and predicted defaults per calendar month.

    Description:
        Predicted defaults are the sum of n_at_risk times the forward-looking
        conditional PD of each cell. TTC uses h0 without the multiplier.

    Args:
        data (pd.DataFrame)         : prepare_cox_data() output.
        multiplier (pd.Series)      : predict_multiplier() output.

    Returns:
        pd.DataFrame: n_at_risk, actual, ttc and predicted per month.
    """

    hazard = 1 - (1 - data["h0"]) ** data["Date"].map(multiplier)

    return pd.DataFrame({
        "n_at_risk": data["n_at_risk"],
        "actual": data["n_default"],
        "ttc": data["n_at_risk"] * data["h0"],
        "predicted": data["n_at_risk"] * hazard
    }).groupby(data["Date"]).sum()


def out_of_time_test(
    data: pd.DataFrame,
    x: pd.DataFrame,
    candidates: pd.DataFrame,
    train_months: int,
    test_months: int
) -> dict:

    """
    Fit the candidate models on earlier months and predict later months.

    Description:
        The training window starts with train_months and grows by test_months.
        Each fold predicts the following months, up to test_months. Training
        uses only defaults observed up to the last training month. The gain of
        a test window is
            (loglik(model) - loglik(TTC)) / (loglik(free) - loglik(TTC))
        where TTC is h0 without any multiplier and free has its own multiplier
        per month. It is positive if the model predicts better than TTC, and 1
        is the best possible. A model passes if the gain is positive in every
        fold and no coefficient changes sign.

    Args:
        data (pd.DataFrame)         : prepare_cox_data() output.
        x (pd.DataFrame)            : Standardised MEVs.
        candidates (pd.DataFrame)   : select_models() output.
        train_months (int)          : Length of the first training window.
        test_months (int)           : Length of each test window.

    Returns:
        dict: {
            table (pd.DataFrame)        : one row per model, highest total gain first,
            folds (pd.DataFrame)        : test windows with TTC A/E and the gain of a constant multiplier,
            multiplier (pd.DataFrame)   : predicted defaults over TTC defaults, test months x models
        }
    """

    def loglik(
        eta: np.ndarray,
        part: dict
    ) -> float:

        """
        Binomial log-likelihood of a set of cells.

        Description:
            Uses the hazard h = 1 - (1 - h0) ** exp(eta).

        Args:
            eta (np.ndarray)    : Linear predictor per cell.
            part (dict)         : Cell arrays.

        Returns:
            float: Log-likelihood.
        """

        hazard = part["h0"] * np.exp(eta)

        return float(np.sum(part["y"] * np.log(-np.expm1(-hazard)) - (part["n"] - part["y"]) * hazard))

    month = x.index.get_indexer(data["Date"])
    cells = {
        "n": data["n_at_risk"].to_numpy(dtype = float),
        "y": data["n_default"].to_numpy(dtype = float),
        "h0": -np.log1p(-data["h0"].to_numpy())
    }
    models = candidates[candidates["variable"] != "const"].groupby("model_name", sort = False)
    members = models["variable"].agg(list)
    full_sign = {name: np.sign(group["coefficient"].to_numpy()) for name, group in models}
    gains, signs, ratios, multipliers, folds = {}, {}, {}, [], []
    total_ttc, total_free = 0.0, 0.0
    totals = dict.fromkeys(members.index, 0.0)

    for start in range(train_months, len(x), test_months):
        stop = min(start + test_months, len(x))
        train = {key: value[month < start] for key, value in cells.items()}
        train_month = month[month < start]
        in_test = (month >= start) & (month < stop)
        test = {key: value[in_test] for key, value in cells.items()}
        test_month = month[in_test] - start
        length = stop - start
        ttc = loglik(eta = np.zeros(len(test_month)), part = test)
        free = _fit(design = np.eye(length), group = test_month, cox = test, start = np.zeros(length))["loglik"]
        constant = _fit(design = np.ones((start, 1)), group = train_month, cox = train, start = [0])["coef"][0]
        expected = np.bincount(test_month, test["n"] * -np.expm1(-test["h0"]), length)
        fold = len(folds) + 1
        folds.append({
            "fold": fold,
            "train_end": x.index[start - 1],
            "test_start": x.index[start],
            "test_end": x.index[stop - 1],
            "ae_ttc": test["y"].sum() / expected.sum(),
            "gain_constant": (loglik(eta = np.full(len(test_month), constant), part = test) - ttc) / (free - ttc)
        })
        total_ttc, total_free = total_ttc + ttc, total_free + free
        multiplier = {}

        for name, mevs in members.items():
            design = np.column_stack([np.ones(len(x)), x[mevs].to_numpy()])
            coef = _fit(design = design[:start], group = train_month, cox = train, start = np.zeros(design.shape[1]))["coef"]
            eta = (design[start:stop] @ coef)[test_month]
            value = loglik(eta = eta, part = test)
            predicted = np.bincount(test_month, test["n"] * -np.expm1(-test["h0"] * np.exp(eta)), length)
            gains[(name, fold)] = (value - ttc) / (free - ttc)
            signs[(name, fold)] = bool((np.sign(coef[1:]) == full_sign[name]).all())
            ratios[(name, fold)] = test["y"].sum() / predicted.sum()
            totals[name] += value
            multiplier[name] = predicted / expected
        multipliers.append(pd.DataFrame(multiplier, index = x.index[start:stop]))

    gain = pd.Series(gains).unstack()
    table = pd.DataFrame({
        "members": members.map(" + ".join),
        "total_gain": (pd.Series(totals) - total_ttc) / (total_free - total_ttc)
    }).join(gain.add_prefix("gain_")).join(pd.Series(ratios).unstack().add_prefix("ae_"))
    table["same_sign"] = pd.Series(signs).unstack().all(axis = 1)
    table["pass"] = (gain > 0).all(axis = 1) & table["same_sign"]

    return {
        "table": table.rename_axis("model_name").sort_values("total_gain", ascending = False),
        "folds": pd.DataFrame(folds).set_index("fold"),
        "multiplier": pd.concat(multipliers)
    }
