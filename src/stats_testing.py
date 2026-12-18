
import warnings
import pandas as pd
import numpy as np

warnings.simplefilter(action = 'ignore', category = pd.errors.PerformanceWarning)
warnings.filterwarnings('ignore', category = RuntimeWarning)
warnings.filterwarnings('ignore', category = UserWarning)

# Lifetime KS Test
def lifetime_ks(
    actual: dict,
    fitted: dict,
    cohort: dict
) -> dict:

    """
    KS-Test for the default timing of lifetime ODR.

    Description:
        The one sample K-S test tests the null hypothesis that a sample of data
        comes from a specified distribution. The sample is the defaulted accounts
        and the observation is the year (or month) in which each account defaults.
        The Gamma function is fitted as the distribution of the default timing,
        therefore the test compares two cumulative distribution functions of the
        default timing over the observed times t = 1, ..., m:
            1. Actual  : F_actual(t) = actual cumulative ODR(t) / actual cumulative ODR(m).
            2. Fitted  : F_fitted(t) = fitted cumulative ODR(t) / fitted cumulative ODR(m).
        D-statistic (KS-Stat) = max |F_actual(t) - F_fitted(t)|.
        The sample size n is the number of observed defaulted accounts in the pool
        (Chain-Ladder imputed values are excluded). The D-critical value at 5%
        significance is taken from the exact table for n <= 50 and 1.358 / sqrt(n)
        for n > 50. A D-statistic smaller than the D-critical value fails to reject
        the null hypothesis, and concludes that the default timing follows the
        fitted Gamma function. The test assesses the shape of the curve only, the
        level is aligned by the unbias calibration.

    Args:
        actual (dict)   : Weighted Chain-Ladder cumulative ODR by pool.
                          {pool (tuple): cumulative ODR (np.ndarray)}
        fitted (dict)   : Gamma fitted cumulative ODR by pool.
                          {pool (tuple): cumulative ODR (np.ndarray)}
        cohort (dict)   : Cohort table (Cumulative ODR) from cohort_builder() by pool.
                          The index level "n" is used to count the observed defaults.
                          {pool (tuple): cohort table (pd.DataFrame)}

    Returns:
        dict: {
            pool (tuple): {
                "n"          : int   — number of observed defaulted accounts,
                "KS-Stat"    : float — D-statistic,
                "D-Critical" : float — D-critical value at 5% significance,
                "Result"     : str   — "Pass" or "Fail"
            }
        }
    """

    d_critical = {
        1: 0.975,   2: 0.842, 3: 0.708,  4: 0.624,  5: 0.563,
        6: 0.519,   7: 0.483, 8: 0.454,  9: 0.43,   10: 0.409,
        11: 0.391, 12: 0.375, 13: 0.361, 14: 0.349, 15: 0.338,
        16: 0.327, 17: 0.318, 18: 0.309, 19: 0.301, 20: 0.294,
        21: 0.287, 22: 0.281, 23: 0.275, 24: 0.269, 25: 0.264,
        26: 0.259, 27: 0.254, 28: 0.25,  29: 0.246, 30: 0.242,
        31: 0.238, 32: 0.234, 33: 0.231, 34: 0.227, 35: 0.224,
        36: 0.221, 37: 0.218, 38: 0.215, 39: 0.213, 40: 0.21
    }

    print("=== Processing ===\n[KS Test for Gamma fitted curves]")

    ks_results = {}

    for i, pool in enumerate(actual.keys()):

        # Default timing distribution over the observed times
        actual_odr = np.asarray(actual[pool], dtype = float)
        m = len(actual_odr)
        fitted_odr = np.asarray(fitted[pool], dtype = float)[:m]
        actual_cdf = actual_odr / actual_odr[-1]
        fitted_cdf = fitted_odr / fitted_odr[-1]
        ks_stat = float(np.max(np.abs(actual_cdf - fitted_cdf)))

        # Number of observed defaulted accounts (Imputed values excluded)
        table = cohort[pool]
        last_cum = table.ffill(axis = 1).iloc[:, -1].to_numpy()
        n_account = table.index.get_level_values("n").to_numpy()
        n = int(round(np.nansum(last_cum * n_account)))

        # Get D-Critical value for the test
        if n > 40 and n <= 45:
            d_crit = 0.198
        elif n > 45 and n <= 50:
            d_crit = 0.188
        elif n > 50:
            d_crit = 1.358 / np.sqrt(n) #Asymptotic critical value at 5% significance
        else:
            d_crit = d_critical[n]

        # KS Test Result
        if ks_stat < d_crit:
            ks_result = "Pass"
        else:
            ks_result = "Fail"

        ks_results[pool] = {
            "n": n,
            "KS-Stat": ks_stat,
            "D-Critical": float(d_crit),
            "Result": ks_result
        }
        print(f"    [✓] Pool {i}: Segment - {pool}")

    return ks_results
