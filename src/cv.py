
import numpy as np
from sklearn.model_selection import StratifiedKFold
from src.config import N_FOLDS, SEED
from src.features import EVENT_COL


def get_stratified_folds(df):
    """
    Stratify on event indicator.
    """
    skf = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    folds = []

    for fold, (train_idx, valid_idx) in enumerate(
        skf.split(df, df[EVENT_COL])
    ):
        folds.append((train_idx, valid_idx))

    return folds
