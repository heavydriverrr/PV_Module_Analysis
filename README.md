# PV Module Analysis

PV Module Analysis is a machine-learning-based fault detection project for photovoltaic (PV) module behavior using simulated I-V curve features.

## Project Overview

This project includes:
- **Model training** from a labeled dataset of 50-point I-V curve features
- **Real-time terminal monitoring** with confidence-based fault predictions
- **Interactive GUI dashboard** for live signal simulation and visualization

The model classifies module state into:
- `0` → Normal
- `1` → Fault

---

## Repository Structure

- `Fault_detector.py`  
  Trains the ML model, evaluates performance, performs a noise stress test, and saves artifacts.

- `realtime_monitoring.py`  
  Runs a continuous terminal-based monitoring loop with simulated real-time readings.

- `dashboard_app.py`  
  Launches a CustomTkinter desktop dashboard with live probability bars and animated I-V curves.

- `pv_fault_dataset.csv`  
  Input dataset used for model training.

- `pv_fault_model.joblib`  
  Serialized trained classification model.

- `pv_scaler.joblib`  
  Serialized `StandardScaler` used during preprocessing.

---

## How It Works

1. Load and preprocess the dataset (`StandardScaler`)
2. Train a `LogisticRegression` classifier
3. Save model and scaler with `joblib`
4. Simulate incoming PV readings with realistic noise and ambiguous transitions
5. Classify each reading as normal or fault and expose probabilities

---

## Requirements

Install Python 3.9+ and the following packages:

- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `joblib`
- `customtkinter`

Example install:

```bash
pip install numpy pandas scikit-learn matplotlib joblib customtkinter
```

---

## Quick Start

### 1) Train / regenerate model artifacts

```bash
python Fault_detector.py
```

This produces:
- `pv_fault_model.joblib`
- `pv_scaler.joblib`

### 2) Run terminal real-time monitoring

```bash
python realtime_monitoring.py
```

### 3) Run GUI dashboard

```bash
python dashboard_app.py
```

---

## Notes

- Keep model/scaler files in the project root so monitoring scripts can load them.
- If model files are missing, run the training script first.
- The monitoring scripts currently use simulated PV signatures to emulate live sensor input.

---

## Future Improvements

- Add support for real sensor data streams (MQTT/serial/REST)
- Add multi-class fault taxonomy
- Add experiment tracking and model versioning
- Add automated tests and packaging

---

## License

No license file is currently included in this repository. Add a `LICENSE` file if you plan to distribute this project.
