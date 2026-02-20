
from typing import List
import pandas as pd
from src.config import HORIZONS


ID_COL = "event_id"
TIME_COL = "time_to_hit_hours"
EVENT_COL = "event"

TARGET_COLS = [TIME_COL, EVENT_COL]

EXCLUDE_COLS = [ID_COL] + TARGET_COLS


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Returns list of feature columns excluding ID and targets.
    """
    return [col for col in df.columns if col not in EXCLUDE_COLS]


def split_features_targets(df: pd.DataFrame):
    """
    Splits dataframe into:
    X, time, event
    """
    feature_cols = get_feature_columns(df)

    X = df[feature_cols].copy()
    y_time = df[TIME_COL].copy()
    y_event = df[EVENT_COL].copy()

    return X, y_time, y_event


def create_horizon_label(df: pd.DataFrame, horizon: int):
    """
    Creates censor-aware binary label for a given horizon.

    Returns:
        valid_mask: rows usable for this horizon
        labels: binary labels for valid rows
    """

    time = df[TIME_COL]
    event = df[EVENT_COL]

    hit_mask = (event == 1) & (time <= horizon)

    censored_after_mask = (event == 0) & (time > horizon)

    censored_before_mask = (event == 0) & (time <= horizon)

    valid_mask = hit_mask | censored_after_mask
    labels = hit_mask.astype(int)

    return valid_mask, labels


def create_all_horizon_labels(df: pd.DataFrame):
    """
    Creates horizon labels for all competition horizons.

    Returns dictionary:
        {horizon: (valid_mask, labels)}
    """

    horizon_dict = {}

    for h in HORIZONS:
        valid_mask, labels = create_horizon_label(df, h)
        horizon_dict[h] = {
            "valid_mask": valid_mask,
            "labels": labels
        }

    return horizon_dict
