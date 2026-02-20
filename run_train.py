

import json
import numpy as np
import pandas as pd
import joblib

from src.config import set_seed, HORIZONS
from src.utils import load_train
from src.features import get_feature_columns
from src.metrics import compute_hybrid_score
from src.paths import get_model_path

from src.models.cox_model import CoxSurvivalModel
from src.models.hazard_model import DiscreteHazardModel
from src.models.rf_hazard import RandomForestHazardModel
from src.models.ensemble import SurvivalEnsemble


SHRINKAGE_ALPHA = 0.9


def apply_72h_shrinkage(probs, alpha=SHRINKAGE_ALPHA, mean_72h=None):
    """
    Step 2: Apply tail shrinkage to 72h probabilities.
    p_72_corrected = alpha * p_72 + (1 - alpha) * mean(p_72_train)
    Preserves ranking but reduces saturation.
    """
    if 72 not in probs:
        return probs, mean_72h
    
    if mean_72h is None:
        mean_72h = float(np.mean(probs[72]))
    
    probs[72] = alpha * probs[72] + (1 - alpha) * mean_72h
    return probs, mean_72h


def main():

    print("Starting training pipeline...")
    set_seed()

    train = load_train()
    feature_cols = get_feature_columns(train)

    print("\n=== Training Cox Model ===")
    cox_model = CoxSurvivalModel(penalizer=0.1)

    cox_risk, cox_probs = cox_model.fit(train, feature_cols)

    cox_scores = compute_hybrid_score(
        train,
        cox_risk,
        cox_probs
    )


    print("\nCox CV Scores:")
    print(cox_scores)
    
    joblib.dump(cox_model.preprocessor, get_model_path("cox_preprocessor.pkl"))
    joblib.dump(cox_model.calibrator, get_model_path("cox_calibrator.pkl"))

    print("\n=== Training Hazard Model (LightGBM) ===")
    hazard_model = DiscreteHazardModel()

    hazard_probs = hazard_model.fit(train, feature_cols)

    hazard_risk = hazard_probs[72]

    hazard_scores = compute_hybrid_score(
        train,
        hazard_risk,
        hazard_probs
    )

    print("\nHazard (LGBM) CV Scores:")
    print(hazard_scores)
    
    joblib.dump(hazard_model.calibrator, get_model_path("hazard_calibrator.pkl"))

    print("\n=== Training Hazard Model (Random Forest) ===")
    rf_model = RandomForestHazardModel()

    rf_probs = rf_model.fit(train, feature_cols)

    rf_risk = rf_probs[72]

    rf_scores = compute_hybrid_score(
        train,
        rf_risk,
        rf_probs
    )

    print("\nHazard (RF) CV Scores:")
    print(rf_scores)
    
    joblib.dump(rf_model.calibrator, get_model_path("rf_calibrator.pkl"))

    print("\n=== Applying 72h Tail Shrinkage ===")
    
    cox_probs, cox_mean_72 = apply_72h_shrinkage(cox_probs)
    hazard_probs, hazard_mean_72 = apply_72h_shrinkage(hazard_probs)
    rf_probs, rf_mean_72 = apply_72h_shrinkage(rf_probs)
    
    shrinkage_config = {
        "alpha": SHRINKAGE_ALPHA,
        "cox_mean_72": cox_mean_72,
        "hazard_mean_72": hazard_mean_72,
        "rf_mean_72": rf_mean_72
    }
    
    shrinkage_path = get_model_path("shrinkage_config.json")
    with open(shrinkage_path, "w") as f:
        json.dump(shrinkage_config, f, indent=2)
    
    print(f"  Cox mean_72h: {cox_mean_72:.4f}")
    print(f"  LGBM mean_72h: {hazard_mean_72:.4f}")
    print(f"  RF mean_72h: {rf_mean_72:.4f}")
    print(f"  Shrinkage alpha: {SHRINKAGE_ALPHA}")

    print("\n=== Optimizing Ensemble Weights ===")
    ensemble = SurvivalEnsemble()

    best_weights, best_score = ensemble.optimize_weight(
        train,
        cox_probs,
        hazard_probs,
        rf_probs,
        cox_risk
    )

    print(f"\nBest Weights: {best_weights}")
    print(f"Best Hybrid Score: {best_score}")


    ensemble.weights = best_weights
    ensemble_probs = ensemble.blend(cox_probs, hazard_probs, rf_probs)
    
    from src.postprocessing import enforce_monotonicity
    ensemble_probs = enforce_monotonicity(ensemble_probs)

    ensemble_scores = compute_hybrid_score(
        train,
        cox_risk,
        ensemble_probs
    )

    print("\nFinal Ensemble CV Scores:")
    print(ensemble_scores)

    ensemble.save_oof(train, ensemble_probs)

    weight_path = get_model_path("ensemble_weight.json")

    with open(weight_path, "w") as f:
        json.dump(best_weights, f)

    print(f"\nSaved ensemble weights to {weight_path}")

    print("\n=== 72h Diagnostics ===")
    for name, probs in [("Cox", cox_probs), ("LGBM", hazard_probs), ("RF", rf_probs), ("Ensemble", ensemble_probs)]:
        p72 = probs[72]
        print(f"  {name:10s} 72h: mean={p72.mean():.4f}, std={p72.std():.4f}, min={p72.min():.4f}, max={p72.max():.4f}, >0.99={np.mean(p72 > 0.99)*100:.1f}%")

    results = {
        "cox": cox_scores,
        "hazard_lgbm": hazard_scores,
        "hazard_rf": rf_scores,
        "ensemble": ensemble_scores,
        "best_weights": best_weights
    }

    log_path = "logs/cv_results.json"

    with open(log_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\nTraining complete. Results logged.")


if __name__ == "__main__":
    main()
