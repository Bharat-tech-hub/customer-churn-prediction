# Customer Churn Prediction and Retention Analytics System

> Status: under development. See `DEVELOPMENT_LOG.md` for progress.

## Overview
End-to-end Python application that ingests customer data (CSV/XLSX), validates and
preprocesses it, trains and compares classifiers, outputs churn probabilities with
configurable risk tiers, and surfaces retention insights in a Streamlit dashboard
with Excel/PDF reports.

## Dataset
To be selected (Milestone 2).

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib, pytest.

## Setup (Windows, PowerShell)
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\utils\verify_env.py
```

## Project structure
See the folder layout in the repository root. Details to be documented in Milestone 18.

## Results
To be filled in only with metrics computed from the documented procedure.

## Limitations
To be documented.

## License
To be chosen.
