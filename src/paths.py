from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OOF_DIR = DATA_DIR / "oof"


MODELS_DIR = BASE_DIR / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"
CALIBRATION_MODELS_DIR = MODELS_DIR / "calibration"


SUBMISSIONS_DIR = BASE_DIR / "submissions"
LOGS_DIR = BASE_DIR / "logs"


def get_raw_path(filename: str):
    return RAW_DIR / filename


def get_processed_path(filename: str):
    return PROCESSED_DIR / filename


def get_oof_path(filename: str):
    return OOF_DIR / filename


def get_submission_path(filename: str):
    return SUBMISSIONS_DIR / filename

def get_model_path(filename: str):
    return TRAINED_MODELS_DIR / filename
