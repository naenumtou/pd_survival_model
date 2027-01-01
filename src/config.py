import numpy as np

# Input data
DATA_PATH = "processed/cohort_train"
ID_COL = "Br_Con"
PERIOD_COL = "AS_OF_DATE"
TIME_COL = "times"
EVENT_COL = "lifetime_flag"
ODR12_COL = "ever_default_12"
MOB_COL = "MOB"
SCORE_COL = "score_band"
BUCKET_COL = "del"

# Segmentation (original segment_4 and segment_5 form the new segment_4, later segments move up by one)
SEGMENT_COL = "segment"
BASE_SEGMENTS = [f"segment_{i}" for i in range(12)]
SEGMENT_MAP = {f"segment_{i}": f"segment_{i if i <= 4 else i - 1}" for i in range(12)} #Original to final label
SEGMENTS = [f"segment_{i}" for i in range(11)]
MIN_SEGMENT_DEFAULTS = 30
RANK_GROUPS = [SEGMENTS[:4], SEGMENTS[4:]]

# Lifetime horizon in months
HORIZON = 120

# TL-GE fit bounds on the log-parameters
TLGE_LOG_BOUNDS = {
    "c": (np.log(1e-3), np.log(1e3)),
    "lam": (np.log(1e-5), np.log(1))
}

# Bootstrap
N_BOOT = 1000
SEED = 42
CI_LEVEL = 0.95

# Backtest thresholds
R2_GREEN = 0.95
R2_AMBER = 0.90
P_GREEN = 0.05
P_AMBER = 0.01
STABILITY_WINDOW_YEARS = 3
STABILITY_STEP_YEARS = 1
STABILITY_GREEN = 0.20
STABILITY_AMBER = 0.30
