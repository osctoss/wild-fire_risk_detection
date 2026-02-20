
import numpy as np
import pandas as pd
import joblib

from lifelines import CoxPHFitter

from src.config import HORIZONS
from src.features import TIME_COL, EVENT_COL
from src.cv import get_stratified_folds
from src.paths import get_model_path, get_oof_path
from src.preprocessing import PreprocessingPipeline
from src.calibration.isotonic import IsotonicCalibrator


class CoxSurvivalModel:

    def __init__(self, penalizer=0.1):
        self.penalizer = penalizer
        self.folds = None
        self.models = []
        self.calibrator = IsotonicCalibrator(horizons=HORIZONS)
        self.preprocessor = PreprocessingPipeline()

    @staticmethod
    def _restricted_time(h, time_index):
        """
        Step 1: Restrict evaluation to min(h, max_observed_time).
        Prevents extrapolation beyond data support.
        """
        t_star = min(h, time_index.max())
        closest_time = time_index[np.abs(time_index - t_star).argmin()]
        return closest_time

    def fit(self, df, feature_cols):
        
        self.preprocessor.fit(df, feature_cols)
        df = self.preprocessor.transform(df)

        self.folds = get_stratified_folds(df)

        n = len(df)
        oof_risk = np.zeros(n)
        oof_probs = {h: np.zeros(n) for h in HORIZONS}
        calibrated_probs = {h: np.zeros(n) for h in HORIZONS}

        for fold, (train_idx, valid_idx) in enumerate(self.folds):

            print(f"\nTraining Cox Fold {fold}")

            df_train = df.iloc[train_idx].copy()
            df_valid = df.iloc[valid_idx].copy()

            cph = CoxPHFitter(penalizer=self.penalizer)
            cph.fit(
                df_train[feature_cols + [TIME_COL, EVENT_COL]],
                duration_col=TIME_COL,
                event_col=EVENT_COL
            )

            self.models.append(cph)

            model_path = get_model_path(f"cox_fold{fold}.pkl")
            joblib.dump(cph, model_path)

            risk_scores = cph.predict_partial_hazard(
                df_valid[feature_cols]
            ).values.flatten()

            oof_risk[valid_idx] = risk_scores

            survival_functions = cph.predict_survival_function(
                df_valid[feature_cols]
            )

            for h in HORIZONS:
                closest_time = self._restricted_time(h, survival_functions.index)

                probs = 1 - survival_functions.loc[closest_time].values
                oof_probs[h][valid_idx] = probs

        for h in HORIZONS:

            print(f"Calibrating Cox for {h}h")

            blend_beta = 0.8 if h == 72 else 1.0

            for fold, (train_idx, valid_idx) in enumerate(self.folds):

                time = df.iloc[train_idx][TIME_COL].values
                event = df.iloc[train_idx][EVENT_COL].values

                hit_mask = (event == 1) & (time <= h)
                censored_after_mask = (event == 0) & (time > h)
                valid_mask_train = hit_mask | censored_after_mask

                y_train = hit_mask[valid_mask_train].astype(int)
                preds_train = oof_probs[h][train_idx][valid_mask_train]

                self.calibrator.fit(preds_train, y_train, horizon=h)

                preds_valid = oof_probs[h][valid_idx]
                
                latest_iso = self.calibrator.calibrators[h][-1]
                calibrated = latest_iso.predict(preds_valid)
                
                if blend_beta < 1.0:
                    calibrated = blend_beta * calibrated + (1.0 - blend_beta) * preds_valid

                calibrated_probs[h][valid_idx] = calibrated

        oof_df = pd.DataFrame({
            "event_id": df["event_id"],
            "risk_cox": oof_risk
        })

        for h in HORIZONS:
            oof_df[f"cox_prob_{h}"] = calibrated_probs[h]

        oof_df.to_parquet(get_oof_path("cox_oof.parquet"), index=False)

        return oof_risk, calibrated_probs

    def predict(self, df, feature_cols):
        
        df = self.preprocessor.transform(df)

        n = len(df)
        probs = {h: np.zeros(n) for h in HORIZONS}
        risk = np.zeros(n)

        for fold, model in enumerate(self.models):

            fold_probs = model.predict_survival_function(
                df[feature_cols]
            )

            risk += model.predict_partial_hazard(
                df[feature_cols]
            ).values.flatten()

            for h in HORIZONS:
                closest_time = self._restricted_time(h, fold_probs.index)

                p = 1 - fold_probs.loc[closest_time].values
                probs[h] += p

        risk /= len(self.models)

        for h in HORIZONS:
            probs[h] /= len(self.models)

        calibrated_probs = {}

        for h in HORIZONS:
            blend_beta = 0.8 if h == 72 else 1.0
            calibrated_probs[h] = self.calibrator.predict(probs[h], horizon=h, blend_beta=blend_beta)

        return risk, calibrated_probs
