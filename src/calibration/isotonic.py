
import numpy as np
from sklearn.isotonic import IsotonicRegression
from typing import Dict, List, Any

class IsotonicCalibrator:
    """
    Wrapper for Isotonic Regression calibration.
    Handles per-horizon calibration.
    """
    def __init__(self, horizons: List[int]):
        self.horizons = horizons
        self.calibrators: Dict[int, Any] = {h: [] for h in horizons}

    def fit(self, preds: np.ndarray, target: np.ndarray, horizon: int):
        """
        Fit a single calibrator for a specific horizon and fold.
        """
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(preds, target)
        self.calibrators[horizon].append(iso)

    def predict(self, preds: np.ndarray, horizon: int, blend_beta: float = 1.0) -> np.ndarray:
        """
        Predict using the average of all fitted calibrators for a horizon.
        
        blend_beta: blending factor toward identity.
            1.0 = pure isotonic (default)
            0.8 = 80% isotonic + 20% raw prediction (reduces overconfidence)
        """
        if not self.calibrators[horizon]:
            return preds

        calibrated_sum = np.zeros_like(preds)
        for iso in self.calibrators[horizon]:
            calibrated_sum += iso.predict(preds)

        calibrated = calibrated_sum / len(self.calibrators[horizon])
        
        if blend_beta < 1.0:
            calibrated = blend_beta * calibrated + (1.0 - blend_beta) * preds

        return calibrated
