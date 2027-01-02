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

# Macroeconomic variables (MEV)
MEV_PATH = "../data/raw/mev_data.csv"
MEV_TYPE = {
    "GDP": "Flow", "FDI": "Flow", "HHD": "Flow", "COPD": "Flow",
    "GOVD": "Flow", "GOVE": "Flow", "IMP": "Flow", "EXP": "Flow",
    "PIR": "Rate", "MLR": "Rate", "WAGE": "Price", "UNEM": "Rate",
    "NEER": "Index", "REER": "Index", "CCI": "Index", "PII": "Index",
    "BSI": "Index", "TOUR": "Flow", "BROLP": "Price", "INDPRO": "Index",
    "CAPU": "Index", "BROMO": "Flow", "FRES": "Flow", "LAB": "Index"
}
MEV_SIGN = { #1: PD rises with the MEV, -1: PD falls, 0: either
    "GDP": -1, "FDI": -1, "HHD": 1, "COPD": -1,
    "GOVD": 1, "GOVE": 0, "IMP": -1, "EXP": -1,
    "PIR": 0, "MLR": 1, "WAGE": -1, "UNEM": 1,
    "NEER": 1, "REER": 1, "CCI": -1, "PII": -1,
    "BSI": -1, "TOUR": -1, "BROLP": 1, "INDPRO": -1,
    "CAPU": -1, "BROMO": -1, "FRES": -1, "LAB": -1
}

# Feature selection
HAC_LAGS = 6
FS_ALPHA = 0.05
N_PER_CLUSTER = 2
MAX_MEV = 3
MAX_VIF = 5

# Cox PH model tests
BG_LAGS = 12
COX_THRESHOLD = {
    "p_value": FS_ALPHA, #Below, HAC
    "vif": MAX_VIF, #Below
    "ph_k": 0.05, #Above
    "ph_segment": 0.05, #Above
    "linearity": 0.05, #Above
    "autocorrelation": 0.05, #Above
    "stationary": 0.10 #At most, as in pd_cohort_model
}

# Final forward-looking model
FWL_MODEL_PATH = "../model/fwl_model.pkl"
SELECTED_MODEL = "MODEL_256" #FDI_C_LAG6M + EXP_LAG6M, chosen by the model owner

# Out-of-time test, not part of the notebook
OOT_TRAIN_MONTHS = 36
OOT_TEST_MONTHS = 12
