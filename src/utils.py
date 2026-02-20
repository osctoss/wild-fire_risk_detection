
import pandas as pd
from src.paths import get_raw_path
from src.features import ID_COL, TIME_COL, EVENT_COL


def load_train():
    return pd.read_csv(get_raw_path("train.csv"))


def load_test():
    return pd.read_csv(get_raw_path("test.csv"))


def load_sample_submission():
    return pd.read_csv(get_raw_path("sample_submission.csv"))


def validate_basic_structure(train_df, test_df):
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    assert train_df[ID_COL].is_unique, "Duplicate IDs in train"
    assert test_df[ID_COL].is_unique, "Duplicate IDs in test"

    train_features = set(train_df.columns) - {TIME_COL, EVENT_COL}
    test_features = set(test_df.columns)

    assert train_features == test_features, \
        "Feature mismatch between train and test"

    print("Feature consistency check passed ✅")


def missing_report(df):
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    return missing.sort_values(ascending=False)


def survival_summary(train_df):
    total = len(train_df)
    events = train_df[EVENT_COL].sum()
    censored = total - events

    print(f"Total samples: {total}")
    print(f"Total events (hits): {events}")
    print(f"Total censored: {censored}")

    print("\nHorizon hit distribution:")
    for h in [12, 24, 48, 72]:
        hits = (
            (train_df[EVENT_COL] == 1) &
            (train_df[TIME_COL] <= h)
        ).sum()

        print(f"  Hits ≤ {h}h: {hits}")
