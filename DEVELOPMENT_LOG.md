# Development Log

## Roadmap
- [x] 1 Environment and project init (LICENSE deferred, see entries)
- [ ] 2 Dataset selection and source verification
- [ ] 3 Dataset inspection and target definition
- [ ] 4 Validation and data-quality report
- [ ] 5 Cleaning and preprocessing pipeline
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

