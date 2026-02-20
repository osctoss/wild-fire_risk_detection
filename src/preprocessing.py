
import pandas as pd
from typing import List, Optional

class PreprocessingPipeline:
    """
    Centralized preprocessing pipeline.
    Currently a placeholder for future feature engineering/cleaning.
    """
    def __init__(self):
        self.feature_cols: Optional[List[str]] = None

    def fit(self, df: pd.DataFrame, feature_cols: List[str]):
        """
        Fit the preprocessing pipeline.
        """
        self.feature_cols = feature_cols
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data.
        Currently returns the dataframe as-is.
        """
        if self.feature_cols is None:
             raise RuntimeError("Pipeline not fitted.")
        
        return df.copy()
