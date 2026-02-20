
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from src.config import set_seed, HORIZONS
from src.utils import load_test
from src.features import get_feature_columns
from src.paths import get_model_path
from src.models.cox_model import CoxSurvivalModel
from src.models.hazard_model import DiscreteHazardModel
from src.models.rf_hazard import RandomForestHazardModel
from src.models.ensemble import SurvivalEnsemble
from src.postprocessing import enforce_monotonicity


def load_trained_cox(feature_cols):

    cox_model = CoxSurvivalModel()

    fold = 0
    while True:
        model_path = get_model_path(f"cox_fold{fold}.pkl")
        if not Path(model_path).exists():
            break

        model = joblib.load(model_path)
        cox_model.models.append(model)
        fold += 1


    if len(cox_model.models) == 0:
        raise RuntimeError("No trained Cox models found.")
        
    try:
        cox_model.preprocessor = joblib.load(get_model_path("cox_preprocessor.pkl"))
        cox_model.calibrator = joblib.load(get_model_path("cox_calibrator.pkl"))
    except FileNotFoundError:
        print("Warning: Cox auxiliary components not found. Inference may fail.")

    return cox_model


def load_trained_hazard(feature_cols):

    hazard_model = DiscreteHazardModel()

    for h in [24, 48, 72]:
        fold = 0
        while True:
            model_path = get_model_path(f"hazard_{h}h_fold{fold}.pkl")
            if not Path(model_path).exists():
                break

            model = joblib.load(model_path)
            hazard_model.models[h].append(model)
            fold += 1

        if len(hazard_model.models[h]) == 0:
            raise RuntimeError(f"No trained hazard models found for {h}h.")

    try:
        hazard_model.calibrator = joblib.load(get_model_path("hazard_calibrator.pkl"))
    except FileNotFoundError:
        print("Warning: Hazard auxiliary components not found. Inference may fail.")

    return hazard_model



def load_trained_rf(feature_cols):

    rf_model = RandomForestHazardModel()

    for h in [24, 48, 72]:
        fold = 0
        while True:
            model_path = get_model_path(f"rf_hazard_{h}h_fold{fold}.pkl")
            if not Path(model_path).exists():
                break

            model = joblib.load(model_path)
            rf_model.models[h].append(model)
            fold += 1

        if len(rf_model.models[h]) == 0:
            raise RuntimeError(f"No trained RF hazard models found for {h}h.")

    try:
        rf_model.calibrator = joblib.load(get_model_path("rf_calibrator.pkl"))
    except FileNotFoundError:
        print("Warning: RF Hazard auxiliary components not found. Inference may fail.")

    return rf_model


def apply_72h_shrinkage(probs, alpha, mean_72h):
    """
    Step 2: Apply tail shrinkage at inference time using saved train mean.
    """
    if 72 in probs:
        probs[72] = alpha * probs[72] + (1 - alpha) * mean_72h
    return probs


def main():

    print("Starting inference...")
    set_seed()

    test = load_test()
    feature_cols = get_feature_columns(test)

    print("Loading Cox models...")
    cox_model = load_trained_cox(feature_cols)

    print("Loading Hazard (LGBM) models...")
    hazard_model = load_trained_hazard(feature_cols)

    print("Loading Hazard (RF) models...")
    rf_model = load_trained_rf(feature_cols)

    weight_path = get_model_path("ensemble_weight.json")

    if not Path(weight_path).exists():
        raise RuntimeError("Ensemble weight file not found.")

    with open(weight_path, "r") as f:
        best_weights = json.load(f)

    ensemble = SurvivalEnsemble(weights=best_weights)

    shrinkage_path = get_model_path("shrinkage_config.json")
    
    if Path(shrinkage_path).exists():
        with open(shrinkage_path, "r") as f:
            shrinkage_config = json.load(f)
        shrinkage_alpha = shrinkage_config["alpha"]
        print(f"Loaded shrinkage config: alpha={shrinkage_alpha}")
    else:
        shrinkage_config = None
        shrinkage_alpha = 1.0
        print("Warning: No shrinkage config found. Skipping 72h shrinkage.")

    print("Predicting Cox...")
    cox_risk, cox_probs = cox_model.predict(test, feature_cols)

    print("Predicting Hazard (LGBM)...")
    hazard_probs = hazard_model.predict(test, feature_cols)

    print("Predicting Hazard (RF)...")
    rf_probs = rf_model.predict(test, feature_cols)

    if shrinkage_config:
        print("Applying 72h tail shrinkage...")
        cox_probs = apply_72h_shrinkage(cox_probs, shrinkage_alpha, shrinkage_config["cox_mean_72"])
        hazard_probs = apply_72h_shrinkage(hazard_probs, shrinkage_alpha, shrinkage_config["hazard_mean_72"])
        rf_probs = apply_72h_shrinkage(rf_probs, shrinkage_alpha, shrinkage_config["rf_mean_72"])

    print("Blending predictions...")
    ensemble_probs = ensemble.blend(cox_probs, hazard_probs, rf_probs)

    ensemble_probs = enforce_monotonicity(ensemble_probs)

    print("\n=== 72h Inference Diagnostics ===")
    for name, probs in [("Cox", cox_probs), ("LGBM", hazard_probs), ("RF", rf_probs), ("Ensemble", ensemble_probs)]:
        p72 = probs[72]
        print(f"  {name:10s} 72h: mean={p72.mean():.4f}, std={p72.std():.4f}, min={p72.min():.4f}, max={p72.max():.4f}")

    submission = pd.DataFrame({
        "event_id": test["event_id"]
    })

    for h in HORIZONS:
        submission[f"prob_{h}h"] = ensemble_probs[h]

    for col in submission.columns[1:]:
        submission[col] = submission[col].clip(0, 1)

    submission_path = "submissions/final_submission.csv"
    submission.to_csv(submission_path, index=False)

    print(f"\nSubmission saved to {submission_path}")
    print("Inference complete.")


if __name__ == "__main__":
    main()
