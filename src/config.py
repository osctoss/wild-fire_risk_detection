
import os
import random
import numpy as np


SEED = 42

def set_seed(seed: int = SEED):
    """
    Set random seed everywhere for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


N_FOLDS = 5
SHUFFLE_FOLDS = True


HORIZONS = [12, 24, 48, 72]
PRIMARY_HORIZON = 48


HYBRID_WEIGHT_CINDEX = 0.3
HYBRID_WEIGHT_BRIER = 0.7

BRIER_WEIGHTS = {
    24: 0.3,
    48: 0.4,
    72: 0.3
}


EARLY_STOPPING_ROUNDS = 100
VERBOSE_EVAL = 100


XGB_COX_PARAMS = {
    "objective": "survival:cox",
    "eval_metric": "cox-nloglik",
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0,
    "min_child_weight": 1,
    "random_state": SEED,
    "seed": SEED
}

LGB_HAZARD_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "verbosity": -1
}
