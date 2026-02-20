# WiDS Wildfire Survival Project

## Overview
This project aims to predict wildfire survival events using a comprehensive machine learning pipeline. The project structure follows a modular approach separating data, code, experiments, and models.

## Structure
- `data/`: Contains raw, processed, and OOF data.
- `src/`: Source code for features, models, calibration, and utils.
- `notebooks/`: Jupyter notebooks for EDA, modeling, and evaluation.
- `experiments/`: YAML configuration files for different experiments.
- `models/`: Saved model artifacts.
- `submissions/`: Output submission files.
- `logs/`: Experiment logs and CV results.

## Usage
1. Place raw data in `data/raw/`.
2. Run notebooks in `notebooks/` sequentially or use the scripts in root.

## Configuration
Configuration settings (paths, seeds, constants) are located in `src/config.py`.
