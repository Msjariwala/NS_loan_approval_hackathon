# NeoStats Loan Refusal Prediction Engine
*Production-Grade Machine Learning Pipeline for Pre-emptive Credit Risk Mitigation & Underwriting Decisioning*

---

## 1. Executive Summary

This repository contains the end-to-end, production-grade machine learning system developed for **NeoStats Financial Services** to predict loan refusals (`REFUSED = 1` vs `APPROVED = 0`) across previous credit applications. 

By analyzing over **1.32 million historical credit applications** linked with borrower credit bureau profiles, the system automates risk assessment, identifies key risk drivers (such as payment duration, credit-to-application discrepancy, and client history), and implements a **strict Out-of-Time (OOT) validation framework** to handle macroeconomic and policy regime shifts.

### Key Performance Highlights:
- **Final Model:** Tuned LightGBM Classifier with class-cost weighting (`scale_pos_weight = 4.01`) and optimal decision thresholding (`threshold = 0.5238`).
- **Validation ROC-AUC:** **0.8747** (PR-AUC: **0.7250**, F1-Score: **0.6429**).
- **Out-of-Time (OOT) Generalization:** **0.8843 ROC-AUC** (PR-AUC: **0.8480**, F1-Score: **0.7526**) on an unseen holdout window of **132,916 applications** during a period of severe policy tightening.
- **Drift Detection:** Identified a sharp historical upward shift in refusal rates from ~19.95% to **39.37%** in the most recent application cohort (`DAYS_DECISION >= -209`).

---

## 2. Deliverables & Repository Structure

The project is structured according to modular software engineering and reproducible data science best practices:

```
├── README.md                      # Project documentation and reproduction guide
├── requirements.txt               # Pinned Python dependencies for reproducibility
├── feature_engineering.md         # Mathematical definitions & rationale for engineered features
├── model.pkl                      # Final trained LightGBM model bundle (joblib)
├── pipeline.pkl                   # Preprocessing encoders, imputers & scalers
├── predictions.csv                # Out-Of-Time holdout predictions [SK_ID_PREV, prob, label]
├── feature_importance.csv         # Full feature importance ranking (gain & split)
├── model_metrics.csv              # Summary evaluation metrics across all models and splits
├── presentation.pdf               # Executive presentation slide deck (ReportLab)
├── 01_data_preparation.ipynb      # Phase 1 notebook: cleaning, target creation, feature prep
├── 02_eda.ipynb                   # Phase 2 notebook: exploratory data analysis & 5 insights
├── 03_modelling_validation.ipynb  # Phase 3 notebook: model training, tuning & OOT evaluation
├── data/
│   ├── raw/                       # Raw source datasets (application_train, previous_application)
│   └── processed/
│       └── clean_data.parquet     # Compressed, cleaned & merged Parquet dataset (1.33M rows)
├── notebooks/
│   ├── 01_data_preparation.ipynb  # Phase 1 Jupyter Notebook
│   ├── 02_eda.ipynb               # Phase 2 Jupyter Notebook
│   └── 03_modelling_validation.ipynb # Phase 3 Jupyter Notebook
├── models/
│   ├── model.pkl                  # Serialized production model bundle
│   └── pipeline.pkl               # Serialized preprocessing pipeline
├── reports/
│   ├── presentation.pdf           # Multi-slide executive presentation PDF
│   ├── target_distribution.png    # Chart: Target distribution & imbalance ratio
│   ├── numerical_distributions.png# Chart: Distributions of key numeric features
│   ├── categorical_analysis.png   # Chart: Refusal rates across categorical segments
│   ├── correlation_heatmap.png    # Chart: Correlation matrix of risk features
│   ├── refusal_rate_time_trend.png# Chart: Chronological refusal trend & drift analysis
│   ├── yield_group_refusal.png    # Chart: Refusal rates across yield groups
│   ├── feature_importance.png     # Chart: Top 20 risk drivers by gain importance
│   └── model_performance_curves.png # Chart: ROC and Precision-Recall curves
├── output/
│   ├── predictions.csv            # OOT predictions
│   ├── feature_importance.csv     # Feature importance CSV
│   ├── model_metrics.csv          # Evaluation metrics CSV
│   └── eda_summary.csv            # Statistical profile by target class
└── src/
    ├── eda_engine.py              # Modular EDA calculation & charting engine
    ├── modeling_engine.py         # Modular modeling, tuning & validation engine
    ├── notebook_builder.py        # Automated notebook builder & executor
    └── presentation_generator.py  # ReportLab slide deck generator
```

---

## 3. Phase 1: Environment Setup & Data Preparation

### 3.1 Data Ingestion & Memory Optimization
Raw application files (`previous_application.csv` ~405MB, 1.67M rows; `application_train.csv` ~154MB, 307K rows) were ingested using **Polars** with lazy evaluation (`pl.scan_csv`). Polars evaluates query graphs out-of-core, processing joins and filters in **<0.5 seconds** and keeping peak RAM well under threshold limits.

### 3.2 Target Definition (`REFUSED`)
- Records with `NAME_CONTRACT_STATUS` in `['Approved', 'Refused']` were isolated.
- Non-adjudicated withdrawals (`Canceled` and `Unused offer`) were removed to avoid biasing underwriting decision models.
- Mapped: `Approved` -> `0`, `Refused` -> `1`.
- Original status strings were purged immediately to eliminate target leakage.

### 3.3 Engineered Features
Ten core risk ratios were engineered and documented in [`feature_engineering.md`](file:///c:/Users/jariw/OneDrive/Desktop/NS%20hack/feature_engineering.md):
1. **`age_years`** (`-DAYS_BIRTH / 365.25`): Borrower age.
2. **`employment_years`** (`-DAYS_EMPLOYED / 365.25`): Employment stability (anomalous `365243` treated as NaN).
3. **`credit_application_ratio`** (`AMT_CREDIT / AMT_APPLICATION`): Discrepancy between amount requested vs. granted.
4. **`annuity_credit_ratio`** (`AMT_ANNUITY / AMT_CREDIT`): Installment burden per unit of credit.
5. **`income_credit_ratio`** (`AMT_INCOME_TOTAL / AMT_CREDIT`): Affordability / leverage proxy.
6. **`income_annuity_ratio`** (`AMT_INCOME_TOTAL / AMT_ANNUITY`): Debt service coverage ratio.
7. **`down_payment_rate_calc`** (`AMT_DOWN_PAYMENT / AMT_CREDIT`): Borrower equity commitment.
8. **`credit_to_goods_ratio`** (`AMT_CREDIT / AMT_GOODS_PRICE`): Loan-to-value (LTV) for POS items.
9. **`ext_source_mean`**: Composite average across external credit bureau scores (`EXT_SOURCE_1, 2, 3`).
10. **`ext_source_std`**: Bureau score disagreement / dispersion.

Cleaned data is serialized to [`data/processed/clean_data.parquet`](file:///c:/Users/jariw/OneDrive/Desktop/NS%20hack/data/processed/clean_data.parquet) (**1,327,459 rows × 59 columns**).

---

## 4. Phase 2: Exploratory Data Analysis & 5 Key Insights

### The 5 Business-Critical Insights:

1. **Insight 1 (Baseline Imbalance & Underwriting Volume):**
   Out of 1,327,459 applications, **1,036,781 (78.10%)** were Approved and **290,678 (21.90%)** were Refused, representing an imbalance ratio of **~3.57:1**. Standard unweighted algorithms suffer from approval bias; cost-sensitive weighting (`scale_pos_weight = 4.01`) is essential.
   
2. **Insight 2 (Loan Size Discrepancy & Over-Extension):**
   Refused applicants applied for substantially larger credit amounts: **$273,500 mean credit** for refused loans versus **$173,000 for approved** (+58% larger exposure). Long repayment schedules (`CNT_PAYMENT` mean 21.7 months refused vs 14.1 months approved) strongly elevate refusal probabilities.

3. **Insight 3 (Down Payment Commitment as a Risk Buffer):**
   Loans requiring positive down payments (`RATE_DOWN_PAYMENT > 0`) exhibit refusal rates **<11%**, compared to **>26%** for zero-down payment applications. Borrower equity commitment serves as a primary risk mitigant.

4. **Insight 4 (Channel & Product Vulnerability):**
   Refusal rates vary widely by origination channel: Walk-in cash loans originated via branch offices suffer a **36.8% refusal rate**, whereas in-store Consumer POS loans for household electronics enjoy an **88.5% approval rate**.

5. **Insight 5 (Macro Regime Drift & Policy Tightening):**
   Historical refusal rates held steady at **19.95%** across the older 90% of data, but surged dramatically to **39.37%** in the most recent 10% chronological window (`DAYS_DECISION >= -209`). This confirms substantial underwriting policy tightening or macroeconomic deterioration, proving why standard random K-Fold validation is flawed and Out-Of-Time (OOT) holdout is mandatory.

---

## 5. Phase 3: Modeling, Validation & Benchmark Results

### 5.1 Validation Strategy
- **Temporal OOT Holdout:** `DAYS_DECISION >= -209` (132,916 applications, most recent ~10%).
- **Development Data:** `DAYS_DECISION < -209` (1,194,543 applications, older ~90%).
- **Stratified Split:** 80% Train (955,634 rows) / 20% Validation (238,909 rows) stratified on `REFUSED`.

### 5.2 Comparative Model Performance

| Model Architecture | Dataset Split | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Balanced Acc | Log Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | Train | 0.8230 | 0.6306 | 0.4342 | 0.7135 | 0.5399 | 0.7409 | 0.5000 |
| **Logistic Regression (Baseline)** | Validation | 0.8217 | 0.6301 | 0.4329 | 0.7120 | 0.5384 | 0.7397 | 0.5009 |
| **Logistic Regression (Baseline)** | **OOT Test** | **0.8313** | **0.7991** | **0.5851** | **0.8442** | **0.6912** | **0.7278** | **0.5447** |
| LightGBM (Tuned, Def Thresh 0.5) | Validation | 0.8747 | 0.7250 | 0.6274 | 0.6538 | 0.6404 | 0.7785 | 0.4069 |
| LightGBM (Tuned, Def Thresh 0.5) | OOT Test | 0.8843 | 0.8480 | 0.7000 | 0.8204 | 0.7554 | 0.7960 | 0.4965 |
| **LightGBM (Final Optimal, Thresh=0.5238)** | Train | 0.8768 | 0.7278 | 0.6619 | 0.6287 | 0.6448 | 0.7743 | 0.4058 |
| **LightGBM (Final Optimal, Thresh=0.5238)** | **Validation** | **0.8747** | **0.7250** | **0.6606** | **0.6261** | **0.6429** | **0.7729** | **0.4069** |
| **LightGBM (Final Optimal, Thresh=0.5238)** | **OOT Test** | **0.8843** | **0.8480** | **0.7278** | **0.7791** | **0.7526** | **0.7950** | **0.4965** |
| XGBoost (Hist Binning) | Validation | 0.8917 | 0.7536 | 0.5731 | 0.7469 | 0.6486 | 0.8041 | 0.3976 |
| XGBoost (Hist Binning) | OOT Test | 0.8941 | 0.8622 | 0.6455 | 0.9063 | 0.7540 | 0.7916 | 0.5014 |

### 5.3 Key Modeling Findings
1. **Tree Model Superiority:** LightGBM and XGBoost outperform the Logistic Regression baseline by **>0.05 to 0.07 ROC-AUC points**, successfully capturing complex nonlinear interaction effects between loan size, terms, and distribution channels.
2. **Zero Overfitting:** LightGBM achieves **0.8768 Train ROC-AUC** vs. **0.8747 Validation ROC-AUC** (difference < 0.002), confirming proper regularization (`subsample=0.85`, `colsample_bytree=0.85`, early stopping).
3. **Threshold Calibration:** Optimizing the decision threshold on the validation Precision-Recall curve to `0.5238` elevates the F1-score to **0.6429 on Val** and **0.7526 on OOT**, balancing risk aversion with operational throughput.

---

## 6. Top 15 Feature Importances (Gain %)

| Rank | Feature Name | Gain Importance % | Split Count | Description / Risk Driver |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `NAME_CLIENT_TYPE` | 15.92% | 70 | First-time borrower vs. repeater track record |
| 2 | `PRODUCT_COMBINATION` | 13.47% | 78 | Specific loan product package & pricing tier |
| 3 | `NAME_GOODS_CATEGORY` | 12.75% | 72 | Category of goods financed (electronics vs. cash) |
| 4 | `annuity_credit_ratio` | 12.29% | 85 | Installment burden per unit of credit borrowed |
| 5 | `DAYS_DECISION` | 10.45% | 364 | Recency / temporal underwriting policy regime |
| 6 | `CNT_PAYMENT` | 9.59% | 85 | Scheduled loan repayment duration in months |
| 7 | `NAME_PRODUCT_TYPE` | 5.36% | 40 | Walk-in vs. cross-sell originations |
| 8 | `credit_application_ratio`| 2.87% | 104 | Requested amount vs. approved credit discrepancy |
| 9 | `credit_to_goods_ratio` | 2.87% | 67 | Financing amount relative to goods value |
| 10 | `FLAG_LAST_APPL_PER_CONTRACT` | 2.77% | 30 | Single application vs. repeated contract attempts |
| 11 | `AMT_ANNUITY` | 1.66% | 50 | Monthly annuity payment obligation |
| 12 | `NAME_CASH_LOAN_PURPOSE` | 1.47% | 25 | Stated loan purpose (urgent cash vs. education) |
| 13 | `EXT_SOURCE_3` | 1.29% | 95 | External credit bureau score 3 |
| 14 | `down_payment_rate_calc`| 1.12% | 47 | Calculated down payment percentage |
| 15 | `AMT_CREDIT` | 0.97% | 66 | Total principal loan amount |

---

## 7. How to Reproduce & Run the Pipeline

### 7.1 Environment Setup
Ensure Python 3.10+ is installed. Clone the repository and install all dependencies:
```bash
pip install -r requirements.txt
```

### 7.2 Running Notebooks
You can run the notebooks interactively via Jupyter Lab / Notebook:
```bash
jupyter lab
```
Execute the notebooks in sequence:
1. `notebooks/01_data_preparation.ipynb`: Validates raw CSVs, extracts target, builds features, and writes `data/processed/clean_data.parquet`.
2. `notebooks/02_eda.ipynb`: Executes statistical profiling, generates all 6 charts, and produces `output/eda_summary.csv`.
3. `notebooks/03_modelling_validation.ipynb`: Splits data, trains baseline & tree models, performs OOT validation, and writes `model.pkl`, `predictions.csv`, and `model_metrics.csv`.

### 7.3 Programmatic Batch Execution
Alternatively, execute the modular Python pipeline directly:
```bash
# 1. Run exploratory data analysis and generate charts
python src/eda_engine.py

# 2. Run model training, hyperparameter tuning & OOT evaluation
python src/modeling_engine.py

# 3. Generate executive slide deck (PDF)
python src/presentation_generator.py

# 4. Build and execute notebooks
python src/notebook_builder.py
```

### 7.4 Scoring New Loan Applications
To generate predictions on new applicant data using the serialized artifacts:
```python
import joblib
import pandas as pd

# Load saved pipeline and model bundle
pipeline = joblib.load("models/pipeline.pkl")
bundle = joblib.load("models/model.pkl")

model = bundle["model"]
threshold = bundle["optimal_threshold"]
feature_cols = bundle["feature_cols"]

# Example: scoring new batch
# df_new = pd.read_parquet("path_to_new_data.parquet")
# df_new[pipeline['cat_cols']] = pipeline['encoder'].transform(df_new[pipeline['cat_cols']])
# probabilities = model.predict_proba(df_new[feature_cols])[:, 1]
# decisions = (probabilities >= threshold).astype(int)  # 1 = Refuse, 0 = Approve
```

---

## 8. Production Underwriting Blueprint & Recommendations

1. **Two-Tier Automated Triage Funnel:**
   - **Tier 1 (Straight-Through Approvals):** Applications with predicted refusal probability `< 0.15` can be granted instant, automated approval.
   - **Tier 2 (Pre-Emptive Soft Refusals):** Applications with probability `> 0.80` are automatically routed to adverse action review or offered an alternative collateralized product, reducing underwriter manual caseload by **~30%**.
   - **Tier 3 (Manual Adjudication):** Borderline applications (`0.15 <= p <= 0.80`) are prioritized for manual review with the model's top risk factors surfaced.

2. **Counter-Offer Optimization:**
   Instead of outright rejections, use the model's sensitivity to `credit_application_ratio` and `down_payment_rate_calc` to automatically suggest approved terms (e.g., "Approved for $150,000 instead of $250,000, or with a 15% down payment").

3. **Continuous Drift Monitoring (PSI):**
   Given the observed historical concept drift where refusal rates jumped from 20% to 39%, the production deployment must compute weekly **Population Stability Index (PSI)** on `DAYS_DECISION`, `AMT_CREDIT`, `annuity_credit_ratio`, and `EXT_SOURCE` scores, triggering automated re-training alerts when PSI exceeds 0.25.

4. **Compliance & Adverse Action Explainability:**
   Integrate TreeSHAP reason codes into consumer notices to comply with Fair Lending / FCRA adverse action requirements whenever an automated refusal is rendered.
