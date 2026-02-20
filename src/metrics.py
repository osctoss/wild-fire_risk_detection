
import numpy as np
from lifelines.utils import concordance_index
from src.config import (
    HORIZONS,
    BRIER_WEIGHTS,
    HYBRID_WEIGHT_CINDEX,
    HYBRID_WEIGHT_BRIER
)
from src.features import TIME_COL, EVENT_COL


def compute_c_index(time, event, risk_scores):
    """
    risk_scores: higher = more urgent (higher risk)
    """
    return concordance_index(time, -risk_scores, event)


def brier_score_at_horizon(df, probs, horizon):
    """
    df: dataframe containing time and event
    probs: predicted probability of hit by horizon
    """

    time = df[TIME_COL].values
    event = df[EVENT_COL].values

    hit_mask = (event == 1) & (time <= horizon)

    censored_after_mask = (event == 0) & (time > horizon)

    valid_mask = hit_mask | censored_after_mask

    if valid_mask.sum() == 0:
        return np.nan

    y_true = hit_mask[valid_mask].astype(int)
    y_pred = probs[valid_mask]

    return np.mean((y_pred - y_true) ** 2)


def compute_weighted_brier(df, prob_dict):
    """
    prob_dict = {
        12: array,
        24: array,
        48: array,
        72: array
    }
    """

    weighted_sum = 0.0
    total_weight = 0.0

    for h, weight in BRIER_WEIGHTS.items():
        brier = brier_score_at_horizon(df, prob_dict[h], h)

        if not np.isnan(brier):
            weighted_sum += weight * brier
            total_weight += weight

    return weighted_sum / total_weight


def compute_hybrid_score(df, risk_scores, prob_dict):
    c_index = compute_c_index(
        df[TIME_COL].values,
        df[EVENT_COL].values,
        risk_scores
    )

    weighted_brier = compute_weighted_brier(df, prob_dict)

    hybrid = (
        HYBRID_WEIGHT_CINDEX * c_index +
        HYBRID_WEIGHT_BRIER * (1 - weighted_brier)
    )

    return {
        "c_index": c_index,
        "weighted_brier": weighted_brier,
        "hybrid": hybrid
    }
