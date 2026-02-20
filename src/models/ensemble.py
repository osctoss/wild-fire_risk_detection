
import numpy as np
import pandas as pd

from src.config import HORIZONS
from src.metrics import compute_hybrid_score
from src.paths import get_oof_path
from src.postprocessing import enforce_monotonicity


class SurvivalEnsemble:

    def __init__(self, weights=None):
        """
        weights: dict with keys 'cox', 'lgbm', 'rf'
        """
        self.weights = weights if weights else {"cox": 0.4, "lgbm": 0.3, "rf": 0.3}

    def blend(self, cox_probs, lgbm_probs, rf_probs):
        """
        probs are dicts keyed by horizon
        """

        ensemble_probs = {}

        for h in HORIZONS:

            if h == 12:
                ensemble_probs[h] = cox_probs[h]

            else:
                w_cox = self.weights.get("cox", 0.34)
                w_lgbm = self.weights.get("lgbm", 0.33)
                w_rf = self.weights.get("rf", 0.33)
                
                total = w_cox + w_lgbm + w_rf
                w_cox /= total
                w_lgbm /= total
                w_rf /= total

                ensemble_probs[h] = (
                    w_cox * cox_probs[h] +
                    w_lgbm * lgbm_probs[h] +
                    w_rf * rf_probs[h]
                )

        ensemble_probs = enforce_monotonicity(ensemble_probs)

        return ensemble_probs

    def optimize_weight(self, df, cox_probs, lgbm_probs, rf_probs, risk_scores):

        best_score = -np.inf
        best_weights = None
        
        steps = np.linspace(0, 1, 11)
        
        for w_c in steps:
            remaining = 1.0 - w_c
            
            if remaining < 1e-9:
                w_l_steps = [0.0]
            else:
                w_l_steps = np.linspace(0, remaining, 11)
                
            for w_l in w_l_steps:
                w_r = remaining - w_l
                
                if w_r < 0: w_r = 0
                
                current_weights = {"cox": w_c, "lgbm": w_l, "rf": w_r}
                self.weights = current_weights
                
                probs = self.blend(cox_probs, lgbm_probs, rf_probs)
                
                scores = compute_hybrid_score(
                    df,
                    risk_scores,
                    probs
                )
                
                if scores["hybrid"] > best_score:
                    best_score = scores["hybrid"]
                    best_weights = current_weights

        self.weights = best_weights

        return best_weights, best_score

    def save_oof(self, df, ensemble_probs):

        oof_df = pd.DataFrame({
            "event_id": df["event_id"]
        })

        for h in HORIZONS:
            oof_df[f"ensemble_prob_{h}"] = ensemble_probs[h]

        oof_df.to_parquet(
            get_oof_path("ensemble_oof.parquet"),
            index=False
        )
