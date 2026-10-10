# NeoStats Loan Refusal Prediction – Phase-by-Phase Plan

## Executive Summary  
We will build a reproducible ML pipeline to predict loan refusals (binary target “REFUSED”) using the provided datasets. Key steps include data preparation, feature engineering, Exploratory Data Analysis (EDA), model training/evaluation, and final packaging of deliverables.  We will use Python (Jupyter notebooks) with libraries like **pandas/Polars**, **scikit-learn**, **XGBoost/LightGBM**, and **imbalanced-learn** for oversampling if needed. To handle large data (~1.6M rows), we will load only required columns, use chunking, or switch to Polars/DuckDB for faster out-of-core processing (Polars can outperform pandas by ~7–40× on large groupby/join operations). We will set seeds for reproducibility and log memory usage, shifting to Polars if memory limits are reached.  Out-of-time (OOT) validation will be implemented by holding out a recent time window based on `DAYS_DECISION`. Class imbalance (refusal likely << approval) will be addressed via oversampling (e.g. SMOTE) or class weighting.  The final outputs include three notebooks, model artifacts (e.g. a saved model, predictions, feature importances, metrics), plus documentation and a presentation. Each phase below has a clear start/stop (will halt at **PAUSE_FOR_APPROVAL**).

```mermaid
gantt
  title Implementation Timeline
  dateFormat  YYYY-MM-DD
  section Phases
    Phase 1: Setup & Data Preparation     :done,    phase1, 2026-10-11, 2d
    Phase 2: Exploratory Data Analysis    :         phase2, after phase1, 3d
    Phase 3: Feature Eng & Modeling       :         phase3, after phase2, 4d
    Phase 4: Reporting & Packaging        :         phase4, after phase3, 2d
```

## Deliverables and Repo Structure  

We will produce the following deliverables (to be organized as below):  

| Deliverable                    | Description                                   |
|-------------------------------|-----------------------------------------------|
| `01_data_preparation.ipynb`   | Notebook: load/clean data, create target, initial features |
| `02_eda.ipynb`                | Notebook: exploratory analysis, charts, insights |
| `03_modelling_validation.ipynb` | Notebook: train/test splits, baseline & tree models, tuning, validation |
| `model.pkl`                   | Serialized final model (e.g. joblib file)     |
| `predictions.csv`             | Final predictions on OOT set                 |
| `feature_importance.csv`      | Feature importance scores from the tree model  |
| `model_metrics.csv`           | Summary of evaluation metrics (train/val/OOT) |
| `feature_engineering.md`      | (Optional) List of engineered features with rationale |
| `README.md`                   | Project overview and instructions            |
| `requirements.txt`            | Python package list for reproducibility       |
| `presentation.pdf`            | Slide deck summary of approach and results    |

The repository will follow a clear structure, for example:

| Path                  | Contents                                 |
|-----------------------|------------------------------------------|
| `/data/raw/`          | Raw CSV files (not committed; add to `.gitignore`) |
| `/data/processed/`    | Cleaned/merged datasets (intermediate files) |
| `/notebooks/`         | Jupyter notebooks (`01_...ipynb`, etc.)    |
| `/models/`            | Saved model file(s), e.g. `model.pkl`       |
| `/reports/`           | `presentation.pdf`, EDA charts (PNGs)       |
| `/src/` *(optional)*  | Any helper scripts or modules             |
| `/output/`            | Predictions CSV, metrics, feature importances |
| `/` (root)            | `README.md`, `requirements.txt`            |

Each phase below will only start once the previous is approved.

---

## Phase 1: Environment Setup & Data Preparation  

**Objective:** Set up the Python environment, load datasets, create the binary target, clean data, and perform initial feature engineering and memory checks.  

**Inputs:**  
- Raw CSVs: `previous_application.csv` (~1.6M rows) and `application_train.csv`.  

**Outputs (files):**  
- Cleaned dataset(s): e.g. `data/processed/clean_data.parquet` or similar.  
- `requirements.txt` with pinned library versions.  
- `feature_engineering.md` listing engineered features (if separate).  

**Notebook:** `01_data_preparation.ipynb`  

**Notebook Steps (cell-by-cell outline):**  
1. **Environment Setup:** Install/import libraries (`pandas`, `numpy`, `polars` (optional), `sklearn`, `xgboost/lightgbm`, `imblearn`, `joblib`, etc.). Set random seed (e.g. `np.random.seed(0)`). Install in a virtual environment and generate `requirements.txt`.  
2. **Load Data:** Read CSVs with memory-efficient options. For pandas: use `usecols` to load needed columns (e.g. `SK_ID_PREV`, `SK_ID_CURR`, `NAME_CONTRACT_STATUS`, `DAYS_DECISION`, `AMT_CREDIT`, etc.), and `dtype` specifications to reduce memory. If pandas struggles, demonstrate Polars usage: `pl.scan_csv(...)` or DuckDB SQL query. Log memory usage (e.g. using `psutil` or `%memit`).  
3. **Create Target:** In `previous_application`, filter to statuses “Approved” or “Refused”; drop “Canceled”/“Unused” rows. Map `NAME_CONTRACT_STATUS`: Approved→0, Refused→1. Save this as new column `REFUSED`. **Test:** Assert that no other status values remain and target rate is 0<rate<1.  
4. **Merge or Link Tables:** If relevant, join `previous_application` to `application_train` on `SK_ID_CURR` to pull in client features (e.g. income, age, employment) for each previous loan. Drop the raw text status column and original IDs if not needed. **Check:** Ensure no target leakage columns remain (e.g. remove `NAME_CONTRACT_STATUS`).  
5. **Missing Data Handling:** Summarize missingness by column. Impute or flag missing values as needed: e.g. fill numerical NaNs with median, categorical with “Unknown”. Save imputation strategy. **Test:** No column should exceed, say, 50% missing; drop columns if above threshold.  
6. **Feature Engineering (initial):** Create a few basic features, e.g.: 
   - **`age_years`** = -DAYS_BIRTH/365 (client age).  
   - **`employment_years`** = -DAYS_EMPLOYED/365.  
   - **`credit_annuity_ratio`** = AMT_CREDIT / AMT_ANNUITY (if ANNUITY exists) – debt-to-payment ratio.  
   - **`income_credit_ratio`** = AMT_INCOME_TOTAL / AMT_CREDIT (affordability).  
   - Record these in `feature_engineering.md`.  
   **Rationale:** such ratios often indicate borrower risk (e.g. high debt ratio).  
7. **Save Clean Data:** Save final cleaned dataframe to disk (CSV or Parquet). Use compression (Parquet/GZIP) to save space.  

**Acceptance Criteria:**  
- All datasets load successfully (or a clear fallback strategy is documented).  
- Target `REFUSED` correctly encoded (0/1).  
- No “Canceled/Unused” records remain.  
- All features have acceptable missingness (<X% by feature).  
- Dataframe sizes (rows) match expectations (sanity check on counts).  
- Example assertion: `0 < data['REFUSED'].mean() < 1`.  
- Log memory usage; if memory >~75% during load, switch to Polars/DuckDB methods as a safeguard.  
- `requirements.txt` builds without errors.  

**Estimated Time:** ~4 hours.  
**Key Commands:** `pd.read_csv(usecols=[...])`, `pl.DataFrame.read_csv()`, `sklearn.utils.random.shuffle`, `df.to_parquet()`, `joblib.dump`.  
**Safety Checks:** Monitor memory; validate no leakage columns; catch exceptions on file I/O; use assertions on critical transforms.  

PAUSE_FOR_APPROVAL

---

## Phase 2: Exploratory Data Analysis (EDA)  

**Objective:** Analyze the cleaned data to understand distributions, correlations, and patterns; generate at least 5 business-relevant insights to guide modeling and feature design.  

**Inputs:**  
- Cleaned dataset from Phase 1 (e.g. `data/processed/clean_data.parquet`).  

**Outputs (files):**  
- EDA summary table/CSV (e.g. basic stats by target, correlations).  
- Charts (PNG) saved to `/reports/` or `/output/`: e.g. target distribution, feature histograms, correlation heatmap, time trends.  
- List of ≥5 insights (to include in report).  

**Notebook:** `02_eda.ipynb`  

**Notebook Steps:**  
1. **Data Summary:** Compute overall stats: count, mean, std for key numeric columns, grouped by `REFUSED`. Create a summary CSV. **Check:** Refusal rate; ensure 0<rate<1.  
2. **Target Distribution:** Plot bar chart of Approved vs Refused. Calculate imbalance ratio.  
3. **Numerical Feature Distributions:** For top numeric features (e.g. `AMT_CREDIT`, `AMT_INCOME_TOTAL`, engineered ratios), plot histograms or boxplots by target class.  
4. **Categorical Features:** Bar plots of top categories (e.g. education, contract type) vs refusal rate.  
5. **Correlation / Heatmap:** Compute Pearson correlations among numeric features; visualize. Check for highly correlated features (=> possible collinearity issues).  
6. **Time-Based Analysis:** If `DAYS_DECISION` (or application date) can be interpreted chronologically, plot refusal rate over time (e.g. monthly buckets) to detect any trends (this informs OOT logic).  
7. **Insights Enumeration:** Summarize at least 5 findings, e.g.:  
   - *Insight 1:* “Refusal rate is X% overall, and is higher among applicants with below-median income.”  
   - *Insight 2:* “Credit-to-income ratio is significantly higher for refused applications.”  
   - *Insight 3:* “Younger applicants (age<30) have a higher refusal fraction than older ones.”  
   - *Insight 4:* “Certain credit purposes (e.g. ‘Higher education’) show different refusal rates.”  
   - *Insight 5:* “There is a slight upward trend in refusals in the last quarter (possible concept drift).”  
   (These are illustrative; actual results will come from data.)  
8. **Save EDA Outputs:** Save plots (`.png`) and summary tables to disk (for later inclusion in report).  

**Acceptance Criteria:**  
- At least 5 bullet-point insights documented in the notebook (and in comments or markdown).  
- All charts render correctly and are saved as image files (e.g. `target_distribution.png`, `correlation_heatmap.png`).  
- No errors in aggregations (spot-check known values).  
- Findings should be actionable (e.g. highlight potential strong predictors or data issues).  

**Estimated Time:** ~3 hours.  
**Key Commands:** `matplotlib`/`seaborn` for plots, `df.describe()`, `df.groupby()`, `sns.heatmap()`.  
**Safety Checks:** Ensure plots do not leak confidential data; confirm no new missing values introduced during EDA; `plt.close()` after saving to avoid memory leak.  

PAUSE_FOR_APPROVAL

---

## Phase 3: Feature Engineering, Modeling, and Validation  

**Objective:** Build the final feature set and train predictive models (baseline and advanced), perform hyperparameter tuning, evaluate on validation sets (including out-of-time), and select the final model.  

**Inputs:**  
- Cleaned data (from Phase 1).  
- New features/insights (from Phase 2, e.g. one-hot encodings, polynomial features, etc.).  

**Outputs (files):**  
- `model.pkl`: final trained model (pickled with `joblib`).  
- `predictions.csv`: model predictions on OOT test set (with ID and probability).  
- `feature_importance.csv`: feature importance from the tree model (feature name, importance).  
- `model_metrics.csv`: row entries for chosen metrics (ROC-AUC, PR-AUC, precision, recall, F1) on train/val/OOT.  

**Notebook:** `03_modelling_validation.ipynb`  

**Notebook Steps:**  
1. **Prepare Data Splits:**  
   - **Out-of-Time (OOT) Test:** Define cutoff using `DAYS_DECISION` or date. E.g. if `DAYS_DECISION` is relative to application date, select the most recent N% of data as OOT (e.g. last 10% of days).  **Rationale:** Mimic production: train on older data, test on newest.  
   - **Train/Val Split:** On remaining data (older records), split into Train (70%) / Validation (15%) / Holdout (15%) sets chronologically or randomly. Use `sklearn.model_selection.train_test_split` with `stratify=REFUSED`. Set `random_state` for reproducibility.  
   - **Sanity Check:** Verify no information from future (OOT) in training features.  
2. **Preprocessing Pipeline:**  
   - Identify numeric vs categorical features. For numeric features, optionally apply scaling (StandardScaler). For categoricals, use one-hot encoding or target encoding. Implement using `ColumnTransformer` or `sklearn.pipeline.Pipeline` so that preprocessing is fit only on training data. Save this preprocessing pipeline (e.g. `pipeline.pkl`).  
   - **Feature Selection (optional):** Use methods like `SelectFromModel` or feature importance thresholds to drop low-importance features. (Document any dropped features.)  
3. **Baseline Model:**  
   - Fit a Logistic Regression (with `class_weight='balanced'` or `C` tuning) on the training set. Evaluate on validation: compute metrics (ROC-AUC, PR-AUC, precision, recall, F1, confusion matrix).  
   - **Record metrics** in `model_metrics.csv` (Baseline row).  
   - Analyze baseline performance to set a benchmark.  
4. **Advanced Model (Tree-based):**  
   - Choose XGBoost or LightGBM for performance. Use `scale_pos_weight` to handle imbalance or oversampling (e.g. `SMOTE` on training data).  
   - **Hyperparameter Tuning:** Use `GridSearchCV` or `RandomizedSearchCV` over a range of (e.g. learning_rate, n_estimators, max_depth, min_child_weight). Use 3-fold CV on training data. Use early stopping if possible.  
   - Select best model; evaluate on validation set (same metrics).  
   - **Threshold Selection:** Using validation precision-recall or ROC curve, choose a probability cutoff that balances precision/recall (e.g. maximize F1 or at least meet business requirements).  
5. **Feature Importance:** Extract feature importances from the final tree model and save to `feature_importance.csv`. Use these to interpret model.  
6. **Out-of-Time Evaluation:**  
   - Apply preprocessing + final model to OOT set. Compute metrics. Compare OOT performance to validation.  
   - **Check:** OOT ROC-AUC should not be drastically lower than validation (if yes, note potential drift).  
7. **Save Final Outputs:**  
   - Save trained model (`joblib.dump`) and preprocessing pipeline.  
   - Write `predictions.csv` with columns `[SK_ID_PREV, predicted_probability, predicted_label]` on OOT set.  
   - Write `model_metrics.csv` summarizing train/val/OOT metrics for final model.  

**Acceptance Criteria:**  
- Final model metrics: ROC-AUC >0.6 (just as an example benchmark), PR-AUC reported, and confusion matrix computed. (Actual thresholds depend on domain.)  
- No data leakage: confirm that none of `application_train` target fields are used.  
- Reproducibility: run the notebook twice and get consistent results (due to set seeds).  
- Check that oversampling (if used) is applied only on training folds. For example, using `imblearn` pipelines or manual `SMOTE`.  
- Confirm memory usage during training; if needed, use `XGBClassifier` with `tree_method='hist'` or move to GPU.  
- Predicted refusal rate (mean of predictions) on OOT should be between that of train and val (sanity check 0<rate<1).  
- All output files exist and have expected rows (e.g. `predictions.csv` length = OOT set size).  

**Estimated Time:** ~6 hours.  
**Key Commands:** `sklearn.model_selection.train_test_split`, `sklearn.compose.ColumnTransformer`, `sklearn.pipeline.Pipeline`, `sklearn.linear_model.LogisticRegression`, `xgboost.XGBClassifier` or `lightgbm.LGBMClassifier`, `imblearn.over_sampling.SMOTE`, `sklearn.metrics.roc_auc_score`/`average_precision_score`/`precision_recall_fscore_support`, `joblib.dump`.  
**Safety Checks:** Assertions on data splits sizes, check no nulls pre-model, monitor CPU/memory during training. If memory grows too large, switch XGBoost to `hist` or reduce data (use Polars to filter columns).  

PAUSE_FOR_APPROVAL

---

## Phase 4: Reporting, Documentation & Finalization  

**Objective:** Assemble all deliverables, write documentation, and prepare the project for hand-off.  

**Inputs:**  
- All outputs from Phases 1–3 (notebooks, data, models, charts, metrics).  

**Outputs (files):**  
- Completed `README.md` with instructions (data dictionary references, how to run notebooks, summary of results).  
- `requirements.txt` final (if not done in Phase 1).  
- `presentation.pdf` summarizing problem, approach, key results (with some EDA charts).  
- Final repository structure cleaned (no raw large files; add `.gitignore` for data/ and env/).  

**Steps:**  
1. **README:** Write an overview of the project, describe data sources, feature list, model pipeline, and instructions to reproduce results (e.g. how to run notebooks). Include high-level findings (e.g. model performance).  
2. **Presentation:** Create slides (PDF) for stakeholders summarizing the use-case, data exploration insights, model approach, key metrics, and next steps. Include charts from EDA and results table.  
3. **Validation:** Double-check file organization matches the recommended structure. Ensure no raw `.csv` or `venv`/`__pycache__` are committed.  
4. **Unit Tests (if desired):** Add any simple assertions or scripts to verify data integrity (e.g. a small script or notebook to reload `model.pkl` and sample predictions). (This is optional given time constraints.)  
5. **Final Sanity:** A quick re-run of each notebook to catch any errors (especially after moving data around).  

**Acceptance Criteria:**  
- `README.md` clearly explains the project and usage.  
- `requirements.txt` builds a working environment.  
- Presentation slides are professional and readable.  
- All required output files (models, CSVs) are present.  
- Repo structure matches plan (use table above as a checklist).  

**Estimated Time:** ~3 hours.  
**Key Tools:** Markdown editor, presentation software (PowerPoint/Beamer), git for version control.  

PAUSE_FOR_APPROVAL

---

Each phase must be **explicitly approved** before moving forward. This plan emphasizes modularity, checks, and documentation so that Google Antigravity AI can execute tasks step-by-step with clear gates. We have cited best practices for data handling: for example, using Polars for large data, preserving out-of-time validation to avoid information leakage, and addressing class imbalance via SMOTE.

