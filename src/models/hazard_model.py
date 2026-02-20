
import numpy as np
import pandas as pd
import joblib

import lightgbm as lgb

from src.config import HORIZONS
from src.features import TIME_COL, EVENT_COL
from src.cv import get_stratified_folds
from src.paths import get_model_path, get_oof_path
from src.calibration.isotonic import IsotonicCalibrator

class DiscreteHazardModel:

    def __init__(self):
        self.folds = None
        self.models = {h: [] for h in [24, 48, 72]}
        self.calibrator = IsotonicCalibrator(horizons=[24, 48, 72])

    @staticmethod
    def create_horizon_dataset(df, horizon):
        time = df[TIME_COL].values
        event = df[EVENT_COL].values

        hit_mask = (event == 1) & (time <= horizon)
        censored_after_mask = (event == 0) & (time > horizon)

        valid_mask = hit_mask | censored_after_mask
        y = hit_mask[valid_mask].astype(int)

        return valid_mask, y

    def fit(self, df, feature_cols):

        self.folds = get_stratified_folds(df)
        n = len(df)

        hazard_horizons = [24, 48, 72]

        oof_probs = {h: np.zeros(n) for h in hazard_horizons}
        calibrated_probs = {h: np.zeros(n) for h in hazard_horizons}

        for h in hazard_horizons:

            print(f"\nTraining Hazard Model for {h}h")

            for fold, (train_idx, valid_idx) in enumerate(self.folds):

                fold_train = df.iloc[train_idx]
                fold_valid = df.iloc[valid_idx]

                train_mask, y_train = self.create_horizon_dataset(fold_train, h)
                valid_mask, y_valid = self.create_horizon_dataset(fold_valid, h)

                X_train = fold_train.loc[train_mask, feature_cols]
                X_valid = fold_valid.loc[valid_mask, feature_cols]

                if h == 72:
                    model = lgb.LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.01,
                        max_depth=1,
                        min_child_samples=40,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        random_state=42
                    )
                else:
                    model = lgb.LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=2,
                        min_child_samples=20,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42
                    )

                model.fit(X_train, y_train)

                self.models[h].append(model)

                model_path = get_model_path(f"hazard_{h}h_fold{fold}.pkl")
                joblib.dump(model, model_path)

                if len(model.classes_) == 2:
                    preds = model.predict_proba(X_valid)[:, 1]
                elif model.classes_[0] == 1:
                    preds = np.ones(len(X_valid))
                else:
                    preds = np.zeros(len(X_valid))

                valid_indices_absolute = valid_idx[valid_mask]
                oof_probs[h][valid_indices_absolute] = preds

        for h in hazard_horizons:

            print(f"Calibrating Hazard Model for {h}h")

            blend_beta = 0.8 if h == 72 else 1.0

            for fold, (train_idx, valid_idx) in enumerate(self.folds):

                fold_train = df.iloc[train_idx]
                fold_valid = df.iloc[valid_idx]

                train_mask, y_train = self.create_horizon_dataset(fold_train, h)
                valid_mask, y_valid = self.create_horizon_dataset(fold_valid, h)

                preds_train = oof_probs[h][train_idx][train_mask]
                preds_valid = oof_probs[h][valid_idx][valid_mask]

                self.calibrator.fit(preds_train, y_train, horizon=h)

                latest_iso = self.calibrator.calibrators[h][-1]
                calibrated = latest_iso.predict(preds_valid)
                
                if blend_beta < 1.0:
                    calibrated = blend_beta * calibrated + (1.0 - blend_beta) * preds_valid

                valid_indices_absolute = valid_idx[valid_mask]
                calibrated_probs[h][valid_indices_absolute] = calibrated

        calibrated_probs_full = {}
        for h in HORIZONS:
            if h == 12:
                calibrated_probs_full[h] = np.zeros(n)
            else:
                calibrated_probs_full[h] = calibrated_probs[h]

        oof_df = pd.DataFrame({
            "event_id": df["event_id"]
        })

        for h in [24, 48, 72]:
            oof_df[f"hazard_prob_{h}"] = calibrated_probs[h]

        oof_df.to_parquet(get_oof_path("hazard_oof.parquet"), index=False)

        return calibrated_probs_full

    def predict(self, df, feature_cols):

        n = len(df)
        hazard_horizons = [24, 48, 72]

        probs = {h: np.zeros(n) for h in hazard_horizons}

        for h in hazard_horizons:
            for model in self.models[h]:
                if len(model.classes_) == 2:
                    pred = model.predict_proba(df[feature_cols])[:, 1]
                elif model.classes_[0] == 1:
                    pred = np.ones(n)
                else:
                    pred = np.zeros(n)
                probs[h] += pred

            probs[h] /= len(self.models[h])

        calibrated_probs = {}
        for h in hazard_horizons:
            blend_beta = 0.8 if h == 72 else 1.0
            calibrated_probs[h] = self.calibrator.predict(probs[h], horizon=h, blend_beta=blend_beta)

        calibrated_probs_full = {}
        for h in HORIZONS:
            if h == 12:
                calibrated_probs_full[h] = np.zeros(n)
            else:
                calibrated_probs_full[h] = calibrated_probs[h]

        return calibrated_probs_full
