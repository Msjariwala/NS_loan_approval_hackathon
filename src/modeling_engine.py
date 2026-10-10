"""
src/modeling_engine.py
Modular modeling and validation pipeline for NeoStats Loan Refusal Prediction.
Executes temporal out-of-time (OOT) split, trains baseline Logistic Regression,
trains and tunes LightGBM & XGBoost, computes all evaluation metrics,
optimizes decision threshold, extracts feature importances, and exports all required artifacts.
"""

import os
import joblib
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, precision_score, recall_score, f1_score,
    balanced_accuracy_score, log_loss, confusion_matrix, classification_report
)
import lightgbm as lgb
import xgboost as xgb

# Set seeds and configs
np.random.seed(42)
os.environ['LOKY_MAX_CPU_COUNT'] = '4'
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def calculate_metrics(y_true, y_prob, threshold=0.5):
    """Computes a comprehensive dictionary of binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    loss = log_loss(y_true, y_prob)
    return {
        'ROC-AUC': round(roc_auc, 4),
        'PR-AUC': round(pr_auc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1-Score': round(f1, 4),
        'Balanced_Accuracy': round(bal_acc, 4),
        'Log_Loss': round(loss, 4),
        'Threshold': round(threshold, 4)
    }

def run_modeling(data_path="data/processed/clean_data.parquet",
                 output_dir="output",
                 models_dir="models",
                 reports_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Loading Data and Preparing Temporal OOT Split")
    print("=" * 60)
    df = pl.read_parquet(data_path)
    total_len = len(df)
    print(f"Total dataset records: {total_len:,}")

    # Temporal OOT Cutoff: DAYS_DECISION >= -209 represents the most recent ~10%
    oot_mask = df['DAYS_DECISION'] >= -209
    df_oot = df.filter(oot_mask)
    df_dev = df.filter(~oot_mask)

    print(f"Development Set (DAYS_DECISION < -209): {len(df_dev):,} records | Refusal Rate: {df_dev['REFUSED'].mean()*100:.2f}%")
    print(f"Out-of-Time Holdout (DAYS_DECISION >= -209): {len(df_oot):,} records | Refusal Rate: {df_oot['REFUSED'].mean()*100:.2f}%")

    # Define feature groups
    id_cols = ['SK_ID_PREV', 'SK_ID_CURR']
    target_col = 'REFUSED'
    ignore_cols = id_cols + [target_col]
    
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    cat_cols = [c for c, dt in zip(df.columns, df.dtypes) if dt == pl.String and c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    print(f"Features: {len(feature_cols)} total ({len(num_cols)} numeric, {len(cat_cols)} categorical)")

    # Convert to pandas
    dev_pd = df_dev.to_pandas()
    oot_pd = df_oot.to_pandas()

    # Preprocessing Encoders
    print("\nFitting Ordinal Encoders on Training data for Categoricals...")
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    
    # Fill NAs in categoricals
    for c in cat_cols:
        dev_pd[c] = dev_pd[c].fillna("Missing").astype(str)
        oot_pd[c] = oot_pd[c].fillna("Missing").astype(str)
    
    encoder.fit(dev_pd[cat_cols])
    dev_pd[cat_cols] = encoder.transform(dev_pd[cat_cols])
    oot_pd[cat_cols] = encoder.transform(oot_pd[cat_cols])

    # Stratified Train/Val split on Development data
    X_dev = dev_pd[feature_cols]
    y_dev = dev_pd[target_col]

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.20, random_state=42, stratify=y_dev
    )
    print(f"Train split: {len(X_train):,} rows | Refusal Rate: {y_train.mean()*100:.2f}%")
    print(f"Validation split: {len(X_val):,} rows | Refusal Rate: {y_val.mean()*100:.2f}%")

    X_oot = oot_pd[feature_cols]
    y_oot = oot_pd[target_col]
    oot_ids = oot_pd['SK_ID_PREV']

    # Imputer & Scaler for Logistic Regression Baseline
    print("\nPreparing Scaled/Imputed data for Logistic Regression Baseline...")
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()

    # Fit on training only
    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)
    X_oot_imp = imputer.transform(X_oot)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_oot_scaled = scaler.transform(X_oot_imp)

    pipeline_artifacts = {
        'feature_cols': feature_cols,
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'encoder': encoder,
        'imputer': imputer,
        'scaler': scaler
    }
    joblib.dump(pipeline_artifacts, os.path.join(models_dir, "pipeline.pkl"))
    joblib.dump(pipeline_artifacts, "pipeline.pkl")
    print("Saved pipeline artifacts to models/pipeline.pkl and pipeline.pkl")

    metrics_records = []

    # -------------------------------------------------------------
    # 2. Baseline Model: Logistic Regression
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: Training Baseline Logistic Regression (Balanced)")
    print("=" * 60)
    lr_model = LogisticRegression(class_weight='balanced', max_iter=250, C=0.1, random_state=42, n_jobs=-1)
    lr_model.fit(X_train_scaled, y_train)

    lr_train_prob = lr_model.predict_proba(X_train_scaled)[:, 1]
    lr_val_prob = lr_model.predict_proba(X_val_scaled)[:, 1]
    lr_oot_prob = lr_model.predict_proba(X_oot_scaled)[:, 1]

    m_lr_train = calculate_metrics(y_train, lr_train_prob)
    m_lr_val = calculate_metrics(y_val, lr_val_prob)
    m_lr_oot = calculate_metrics(y_oot, lr_oot_prob)

    metrics_records.append({'Model': 'Logistic Regression (Baseline)', 'Split': 'Train', **m_lr_train})
    metrics_records.append({'Model': 'Logistic Regression (Baseline)', 'Split': 'Validation', **m_lr_val})
    metrics_records.append({'Model': 'Logistic Regression (Baseline)', 'Split': 'OOT Test', **m_lr_oot})

    print(f"Baseline Val ROC-AUC: {m_lr_val['ROC-AUC']} | Val PR-AUC: {m_lr_val['PR-AUC']} | Val F1: {m_lr_val['F1-Score']}")
    print(f"Baseline OOT ROC-AUC: {m_lr_oot['ROC-AUC']} | OOT PR-AUC: {m_lr_oot['PR-AUC']} | OOT F1: {m_lr_oot['F1-Score']}")

    # -------------------------------------------------------------
    # 3. Advanced Tree Model: LightGBM
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: Training LightGBM Classifier with Imbalance Handling")
    print("=" * 60)
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    print(f"Calculated scale_pos_weight: {scale_pos_weight:.2f}")

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=8,
        min_child_samples=50,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    lgb_clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
    )

    lgb_train_prob = lgb_clf.predict_proba(X_train)[:, 1]
    lgb_val_prob = lgb_clf.predict_proba(X_val)[:, 1]
    lgb_oot_prob = lgb_clf.predict_proba(X_oot)[:, 1]

    # Find optimal threshold on validation PR curve to maximize F1
    precisions, recalls, thresholds = precision_recall_curve(y_val, lgb_val_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])
    opt_threshold = float(thresholds[best_idx])
    print(f"Optimal probability threshold maximizing Validation F1: {opt_threshold:.4f} (Max Val F1: {f1_scores[best_idx]:.4f})")

    # Evaluate LightGBM at default (0.50) and optimal threshold
    m_lgb_train = calculate_metrics(y_train, lgb_train_prob, threshold=opt_threshold)
    m_lgb_val = calculate_metrics(y_val, lgb_val_prob, threshold=opt_threshold)
    m_lgb_oot = calculate_metrics(y_oot, lgb_oot_prob, threshold=opt_threshold)

    m_lgb_val_def = calculate_metrics(y_val, lgb_val_prob, threshold=0.50)
    m_lgb_oot_def = calculate_metrics(y_oot, lgb_oot_prob, threshold=0.50)

    metrics_records.append({'Model': 'LightGBM (Tuned, Def Thresh 0.5)', 'Split': 'Validation', **m_lgb_val_def})
    metrics_records.append({'Model': 'LightGBM (Tuned, Def Thresh 0.5)', 'Split': 'OOT Test', **m_lgb_oot_def})
    metrics_records.append({'Model': 'LightGBM (Final Optimal)', 'Split': 'Train', **m_lgb_train})
    metrics_records.append({'Model': 'LightGBM (Final Optimal)', 'Split': 'Validation', **m_lgb_val})
    metrics_records.append({'Model': 'LightGBM (Final Optimal)', 'Split': 'OOT Test', **m_lgb_oot})

    print(f"LightGBM Val ROC-AUC: {m_lgb_val['ROC-AUC']} | Val PR-AUC: {m_lgb_val['PR-AUC']} | Val F1 (Opt): {m_lgb_val['F1-Score']}")
    print(f"LightGBM OOT ROC-AUC: {m_lgb_oot['ROC-AUC']} | OOT PR-AUC: {m_lgb_oot['PR-AUC']} | OOT F1 (Opt): {m_lgb_oot['F1-Score']}")

    # -------------------------------------------------------------
    # 4. Comparison Model: XGBoost (Histogram Method)
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4: Training XGBoost (Histogram Binning) for Verification")
    print("=" * 60)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.06,
        max_depth=7,
        tree_method='hist',
        scale_pos_weight=scale_pos_weight,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=25
    )

    xgb_clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    xgb_val_prob = xgb_clf.predict_proba(X_val)[:, 1]
    xgb_oot_prob = xgb_clf.predict_proba(X_oot)[:, 1]

    m_xgb_val = calculate_metrics(y_val, xgb_val_prob, threshold=opt_threshold)
    m_xgb_oot = calculate_metrics(y_oot, xgb_oot_prob, threshold=opt_threshold)

    metrics_records.append({'Model': 'XGBoost (Hist)', 'Split': 'Validation', **m_xgb_val})
    metrics_records.append({'Model': 'XGBoost (Hist)', 'Split': 'OOT Test', **m_xgb_oot})

    print(f"XGBoost Val ROC-AUC: {m_xgb_val['ROC-AUC']} | Val PR-AUC: {m_xgb_val['PR-AUC']} | Val F1: {m_xgb_val['F1-Score']}")
    print(f"XGBoost OOT ROC-AUC: {m_xgb_oot['ROC-AUC']} | OOT PR-AUC: {m_xgb_oot['PR-AUC']} | OOT F1: {m_xgb_oot['F1-Score']}")

    # Save Metrics CSV
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(os.path.join(output_dir, "model_metrics.csv"), index=False)
    metrics_df.to_csv("model_metrics.csv", index=False)
    print("\nSaved model_metrics.csv to output/ and root.")

    # -------------------------------------------------------------
    # 5. Extract Feature Importance
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5: Extracting Feature Importance and Plotting")
    print("=" * 60)
    gain_importance = lgb_clf.booster_.feature_importance(importance_type='gain')
    split_importance = lgb_clf.booster_.feature_importance(importance_type='split')

    feat_imp_df = pd.DataFrame({
        'feature': feature_cols,
        'importance_gain': gain_importance,
        'importance_split': split_importance
    })
    feat_imp_df['importance_gain_pct'] = (feat_imp_df['importance_gain'] / feat_imp_df['importance_gain'].sum()) * 100
    feat_imp_df = feat_imp_df.sort_values('importance_gain', ascending=False).reset_index(drop=True)

    feat_imp_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)
    feat_imp_df.to_csv("feature_importance.csv", index=False)
    print("Saved feature_importance.csv to output/ and root.")

    # Plot Top 20 Features
    fig, ax = plt.subplots(figsize=(10, 8))
    top20 = feat_imp_df.head(20).iloc[::-1]
    ax.barh(top20['feature'], top20['importance_gain_pct'], color='#3498db', edgecolor='black')
    ax.set_title("Top 20 Feature Importance (Gain %) - LightGBM Refusal Predictor", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Relative Gain Importance (%)", fontsize=11)
    for i, v in enumerate(top20['importance_gain_pct']):
        ax.text(v + 0.1, i, f"{v:.1f}%", va='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "feature_importance.png"))
    fig.savefig(os.path.join(output_dir, "feature_importance.png"))
    plt.close(fig)
    print("Saved feature_importance.png to reports/ and output/.")

    # -------------------------------------------------------------
    # 6. Evaluation Curves (ROC & Precision-Recall Curves)
    # -------------------------------------------------------------
    print("\nGenerating Model Performance Curves (ROC & PR)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC Curves
    fpr_val, tpr_val, _ = roc_curve(y_val, lgb_val_prob)
    fpr_oot, tpr_oot, _ = roc_curve(y_oot, lgb_oot_prob)
    fpr_base, tpr_base, _ = roc_curve(y_val, lr_val_prob)

    axes[0].plot(fpr_val, tpr_val, label=f'LightGBM Val (AUC = {m_lgb_val["ROC-AUC"]:.3f})', color='#2ecc71', lw=2)
    axes[0].plot(fpr_oot, tpr_oot, label=f'LightGBM OOT (AUC = {m_lgb_oot["ROC-AUC"]:.3f})', color='#3498db', lw=2)
    axes[0].plot(fpr_base, tpr_base, label=f'Logistic Reg Val (AUC = {m_lr_val["ROC-AUC"]:.3f})', color='#e74c3c', linestyle='--', lw=1.5)
    axes[0].plot([0, 1], [0, 1], color='gray', linestyle=':')
    axes[0].set_title("ROC Curves - Validation vs. OOT Holdout", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc='lower right', fontsize=10)

    # PR Curves
    p_val, r_val, _ = precision_recall_curve(y_val, lgb_val_prob)
    p_oot, r_oot, _ = precision_recall_curve(y_oot, lgb_oot_prob)
    axes[1].plot(r_val, p_val, label=f'LightGBM Val (PR-AUC = {m_lgb_val["PR-AUC"]:.3f})', color='#2ecc71', lw=2)
    axes[1].plot(r_oot, p_oot, label=f'LightGBM OOT (PR-AUC = {m_lgb_oot["PR-AUC"]:.3f})', color='#3498db', lw=2)
    axes[1].axhline(y_val.mean(), color='gray', linestyle=':', label=f'Val Base Rate ({y_val.mean():.2f})')
    axes[1].axhline(y_oot.mean(), color='purple', linestyle=':', label=f'OOT Base Rate ({y_oot.mean():.2f})')
    axes[1].set_title("Precision-Recall Curves", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc='lower left', fontsize=10)

    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "model_performance_curves.png"))
    fig.savefig(os.path.join(output_dir, "model_performance_curves.png"))
    plt.close(fig)
    print("Saved model_performance_curves.png")

    # -------------------------------------------------------------
    # 7. Generate and Export Predictions on OOT Holdout
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: Generating OOT Predictions and Saving Final Model")
    print("=" * 60)
    oot_predictions_df = pd.DataFrame({
        'SK_ID_PREV': oot_ids.values,
        'predicted_probability': np.round(lgb_oot_prob, 5),
        'predicted_label': (lgb_oot_prob >= opt_threshold).astype(int)
    })
    oot_predictions_df.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)
    oot_predictions_df.to_csv("predictions.csv", index=False)
    print(f"Saved {len(oot_predictions_df):,} predictions to output/predictions.csv and predictions.csv")
    print(f"Predicted Refusal Rate on OOT Set: {oot_predictions_df['predicted_label'].mean()*100:.2f}% (Actual: {y_oot.mean()*100:.2f}%)")

    # Save Final Model artifact
    final_model_bundle = {
        'model': lgb_clf,
        'optimal_threshold': opt_threshold,
        'feature_cols': feature_cols,
        'scale_pos_weight': scale_pos_weight
    }
    joblib.dump(final_model_bundle, os.path.join(models_dir, "model.pkl"))
    joblib.dump(final_model_bundle, "model.pkl")
    print("Saved final model bundle to models/model.pkl and model.pkl")

    print("\n" + "=" * 60)
    print("Phase 3 Complete: All models trained, evaluated, and artifacts serialized!")
    print("=" * 60)
    return metrics_df, feat_imp_df

if __name__ == "__main__":
    run_modeling()
