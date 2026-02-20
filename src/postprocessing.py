
import numpy as np
from typing import Dict

def enforce_monotonicity(probs: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    """
    Enforce monotonic increasing probabilities over time.
    prob_12 <= prob_24 <= prob_48 <= prob_72
    """
    mon_probs = {k: v.copy() for k, v in probs.items()}
    
    sorted_horizons = sorted(mon_probs.keys())
    
    for i in range(len(sorted_horizons) - 1):
        h_curr = sorted_horizons[i]
        h_next = sorted_horizons[i+1]
        
        mon_probs[h_next] = np.maximum(mon_probs[h_curr], mon_probs[h_next])
        
    return mon_probs
