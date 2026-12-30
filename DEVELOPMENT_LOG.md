# Development Log

## Roadmap
- [x] 1 Environment and project init (LICENSE deferred, see entries)
- [x] 2 Dataset selection and source verification (license unverified)
- [x] 3 Dataset inspection and target definition
- [x] 4 Validation and data-quality report
- [x] 5 Cleaning and preprocessing pipeline
- [ ] 6 Exploratory data analysis
- [ ] 7 Feature engineering and leakage review
- [ ] 8 Baseline model and split strategy
- [ ] 9 Model training and comparison
- [ ] 10 Evaluation, calibration, threshold selection
- [ ] 11 Risk segmentation and interpretability
- [ ] 12 Retention analytics and insights
- [ ] 13 Streamlit dashboard
- [ ] 14 Single and batch prediction
- [ ] 15 Model persistence and reproducibility
- [ ] 16 Excel and PDF reporting
- [ ] 17 Testing, security checks, integration
- [ ] 18 Documentation, screenshots, GitHub prep

## Entries

### 2026-11-24 to 2026-11-26, Milestone 1 (complete, LICENSE deferred)
- Environment: Windows 11, AMD Ryzen 5 4600H (6 cores / 12 threads), 23.4 GB RAM, CPU-only.
- Python 3.14.2 chosen after a wheel dry run succeeded for all core packages. Python 3.12 is installed as a fallback.
- First venv was deleted and recreated after an interrupted pip upgrade left a broken `~ip` folder.
- Core packages installed (wheels only): pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1,
  matplotlib 3.11.2, seaborn 0.13.2, plotly 7.1.0, streamlit 1.67.0, joblib 1.6.0, pytest 9.2.0.
- `src/utils/verify_env.py`: all imports and both smoke tests passed.
- `requirements.txt` generated from the verified environment (52 pinned lines).
- Note: pandas 3.x changed some defaults (e.g. string dtype); check dtype handling in Milestone 3.
- LICENSE deferred by owner. Must be chosen and added before Milestone 18 (GitHub prep) and before the repo is promoted as a portfolio piece.
- GitHub repo created (public, empty): https://github.com/Bharat-tech-hub/customer-churn-prediction
- Local Git repo initialized on `main`; scaffold committed as 9c22c59.
- Working rule 33 added by owner: every code block states where to run it (terminal and folder, file path, or notebook cell).
- First push to GitHub done 2026-11-26; local main and origin/main in sync at b27ae47.
- Milestone 1 closed with LICENSE exception.


### 2026-11-29, Milestone 2 (complete, license unverified)
- Dataset: IBM Telco Customer Churn (21 columns), from IBM/telco-customer-churn-on-icp4d, file data/Telco-Customer-Churn.csv. Downloaded 2026-11-29 (first two attempts failed with DNS errors, third succeeded).
- Fingerprint: shape (7043, 21), size 970457 bytes, SHA-256 16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91
- License unverified (third-party mirrors say CC BY 4.0, not authoritative). Raw CSV is git-ignored (rule data/raw/*) and not committed.
- Churn is a status flag (left within the last month per IBM) with no timestamps or horizon, so predictions are historical classification, not a forecast.



### 2026-11-29, Milestone 3 (complete): inspection results
- Added src/data/inspect_dataset.py and tests/test_inspect_dataset.py (5 tests passed).
- Shape (7043, 21). No NaN. TotalCharges stored as text with 11 blank values; 7032 parse as numbers.
- 0 fully duplicated rows; 22 duplicated ignoring customerID. customerID: 7043 unique (identifier).
- Target Churn: No 5174 (73.46%), Yes 1869 (26.54%). Labels consistent.
- Target definition (proposed): Churn Yes = 1. Status flag, no horizon: historical classification, not a forecast.
- Check results: all 11 blank TotalCharges rows have tenure == 0 and Churn == No; all tenure == 0 rows are blank.
- 33 groups of feature-identical customers (excluding ID and label); 18 groups have conflicting Churn labels (label noise).
- TotalCharges vs tenure*MonthlyCharges: relative gap median 0.020, 75th pct 0.042, max 0.451 (related, not identical).
- Proposed handling (pending owner approval): blank TotalCharges -> 0.0 (assumption: not yet billed); keep near-duplicates and use a group-aware split in Milestone 8.
- Open items: leakage review of tenure/TotalCharges (Milestone 7); use of gender/SeniorCitizen (decide in Milestone 7).


### 2026-11-29, Milestone 3 closed: agreed data rules (owner approved all proposals)
1. Target: Churn, Yes = 1 (positive class), No = 0. Status flag with no time horizon, so predictions are historical classification, not a forecast.
2. customerID is an identifier: excluded from model features, kept as the key in prediction outputs.
3. "No phone service" / "No internet service" are kept as valid categories for now (default; revisit in Milestone 7).
4. gender and SeniorCitizen: kept for now; final decision in Milestone 7.
5. Blank TotalCharges (11 rows, all tenure == 0) are set to 0.0. ASSUMPTION: not yet billed. Fixed rule, not learned from data.
6. Near-identical customers are all kept; Milestone 8 will use a group-aware split to avoid duplicate leakage (default; confirm in Milestone 8).
- Known data limits: 18 of 33 identical-feature groups have conflicting Churn labels (label noise); license unverified.

### 2026-12-29, Milestone 4 (complete): training-data validation
- Added config/dataset_config.json, src/utils/config.py, src/data/validation.py and tests (BLOCKING vs WARNING findings; assert_trainable gate).
- Real-data result: BLOCKING=0, WARNING=5 after fixing a false positive (TotalCharges flagged high_cardinality because it is stored as text; numeric-like text columns are now skipped). Training allowed. 31 tests passing.
- Warnings: class_imbalance (26.54%), blank_values and numeric_stored_as_text (TotalCharges, 11 blank), feature_identical_rows (33 groups), conflicting_labels (18 groups).
- Remaining for Milestone 4: schema-based checks for prediction data (missing columns, unseen categories) and a data-quality summary.


### 2026-12-29, Milestone 4 closed: prediction-data validation, schema and quality summary
- Added src/data/schema.py (FeatureSchema built from training data, saved as JSON: column names and category levels only), src/data/prediction_validation.py and src/data/quality_summary.py, with tests. 58 tests passing.
- Schema from real data: 19 features (4 numeric: SeniorCitizen, tenure, MonthlyCharges, TotalCharges; 15 categorical). customerID is an ID and Churn is the target; neither is a feature.
- Raw file validated as prediction data: BLOCKING=0, WARNING=2 (target column present and ignored; 11 blank TotalCharges).
- Per-column summary: only TotalCharges has blanks (11, 0.16%); no NaN anywhere.
- Demo on a deliberately broken copy (outside the repo): BLOCKING=2 (missing tenure column, 2 negative MonthlyCharges), WARNING=2 (unseen Contract level in 3 rows, 11 blank TotalCharges), exit code 2.
- Design commitments for Milestone 5: unseen categories are warnings, so the encoder must ignore them rather than crash. Blank TotalCharges is set to 0.0 by a fixed rule (agreed assumption), not learned.
- Known cosmetic shortcut: the prediction CLI rewrites "TRAINING" to "PREDICTION" in the summary text. Display only.

### 2026-12-29, Milestone 5 (complete): step 1, deterministic cleaning
- Added src/data/cleaning.py (clean_frame, stateless DataCleaner, prepare_training_xy, select_features) and blank_fill_rules in the config. 77 tests passing.
- Refinement of the approved rule: blank TotalCharges becomes 0.0 only when tenure == 0 (same result on this data: 11 rows, all tenure == 0). Blanks that do not match stay missing and are imputed later, on the training split only.
- Real-data run: 7043 rows, 19 features, no other blanks or invalid numbers, target counts {0: 5174, 1: 1869}, cleaned file written to data/processed/ (git-ignored). Raw file hash unchanged.
- Cleaning logs counts only, never customer values.


### 2026-12-30, Milestone 5 closed: step 2, learned preprocessing pipeline
- Added src/features/preprocessing.py (build_preprocessor, feature_names, transform_to_frame, smoke-check CLI) and tests/test_preprocessing.py. 89 tests passing.
- Pipeline: DataCleaner (fixed rules) then ColumnTransformer: numeric = median imputation (keep_empty_features) + StandardScaler; categorical = OneHotEncoder(handle_unknown="ignore", dense). Unfitted until fit() is called; no target needed to fit or transform.
- Smoke check on real data (throwaway stratified 80/20, seed 42, NOT the project split): 5634 train / 1409 held-out rows, churn share 0.2654 in both, 45 output columns (4 numeric + 41 encoded), 0 NaN cells, scaler fit on train only (train means 0.0, held-out means about -0.016 to -0.043), unseen category encodes as all zeros.
- Not saved yet: persisting the fitted pipeline with metadata is Milestone 15.
- Open: the project split must be group-aware for the 33 feature-identical groups (Milestone 8); gender/SeniorCitizen decision and TotalCharges/tenure leakage review (Milestone 7).

### 2026-12-30, Milestone 6 (in progress): step 1, EDA helpers and terminal report
- Added src/analytics/eda.py (wilson_interval, churn_rate_by_category, churn_rate_by_bins, churn_rate_by_columns, numeric_summary_by_target, quantile_edges, build_eda_frame, terminal report) and tests/test_eda.py. Test result: 105 passed in 4.37s
- Observed (descriptive, one snapshot, no causes): 7043 customers, 1869 churned, 26.54 percent. Churned customers have lower tenure (mean 17.98 vs 37.57) and higher MonthlyCharges (74.44 vs 61.27). Churn by tenure quartile: 49.78, 28.34, 18.85, 7.75 percent. By MonthlyCharges quartile: 11.24, 24.58, 37.51, 32.88 percent (not monotonic).
- Highest observed churn segments: Electronic check 45.29, Month-to-month 42.71, Fiber optic 41.89, no OnlineSecurity 41.77, SeniorCitizen 41.68, no TechSupport 41.64 percent. Lowest: Two year contract 2.83, no internet service 7.40 percent.
- Notes: TotalCharges mostly tracks tenure (review in Milestone 7). The six No internet service levels describe the same 1526 customers (redundant, candidate to collapse). Segments overlap, so rankings are not independent.
- Next: notebooks/02_eda.ipynb with charts (needs ipykernel approval).

- Dependency added with owner approval: ipykernel (for the EDA notebook). Installed: ipykernel 7.4.0, IPython 9.19.1, jupyter_client 8.10.0. Dry run first showed 22 packages, all wheels, no conflicts. Full test suite re-run after install: 105 passed in 4.25s. requirements.txt re-pinned from the working environment.

- Dependency added with owner approval: ipykernel (for the EDA notebook). Installed: ipykernel 7.4.0, IPython 9.19.1, jupyter_client 8.10.0. Dry run first showed 22 packages, all wheels, no conflicts. Full test suite re-run after install: 105 passed in 3.96s. requirements.txt re-pinned from the working environment.
