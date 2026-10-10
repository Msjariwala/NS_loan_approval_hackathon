"""
src/eda_engine.py
Modular engine for Exploratory Data Analysis (EDA) of the NeoStats Loan Refusal dataset.
Generates publication-quality charts and computes summary statistics.
"""

import os
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set aesthetics
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 300
PALETTE = {'Approved (0)': '#2ecc71', 'Refused (1)': '#e74c3c'}
PRIMARY_COLOR = '#2c3e50'
ACCENT_COLOR = '#3498db'

def run_eda(data_path="data/processed/clean_data.parquet",
            output_dir="output",
            reports_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    print(f"Loading cleaned dataset from {data_path}...")
    df = pl.read_parquet(data_path)
    total_rows = len(df)
    refused_rows = len(df.filter(pl.col('REFUSED') == 1))
    approved_rows = total_rows - refused_rows
    refusal_rate = (refused_rows / total_rows) * 100
    
    print(f"Dataset summary: {total_rows:,} rows | Approved: {approved_rows:,} ({100 - refusal_rate:.2f}%) | Refused: {refused_rows:,} ({refusal_rate:.2f}%)")
    
    # -------------------------------------------------------------
    # 1. Target Summary & Distribution Chart
    # -------------------------------------------------------------
    print("Generating Chart 1: Target Distribution...")
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(['Approved (0)', 'Refused (1)'], [approved_rows, refused_rows],
                  color=[PALETTE['Approved (0)'], PALETTE['Refused (1)']],
                  edgecolor='black', linewidth=1.2, width=0.55)
    
    for bar in bars:
        h = bar.get_height()
        pct = (h / total_rows) * 100
        ax.annotate(f"{h:,.0f}\n({pct:.2f}%)",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 6), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_title("NeoStats Loan Refusal Target Distribution (REFUSED)", fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel("Application Count", fontsize=12)
    ax.set_ylim(0, total_rows * 0.95)
    ax.text(0.5, 0.85, f"Total Applications: {total_rows:,}\nClass Imbalance Ratio: ~{approved_rows/refused_rows:.2f}:1",
            transform=ax.transAxes, ha='center', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#bdc3c7'))
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "target_distribution.png"))
    fig.savefig(os.path.join(output_dir, "target_distribution.png"))
    plt.close(fig)

    # -------------------------------------------------------------
    # 2. Summary Statistics by Target (CSV)
    # -------------------------------------------------------------
    print("Computing numerical summary statistics by target...")
    num_cols = [
        'AMT_CREDIT', 'AMT_APPLICATION', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
        'CNT_PAYMENT', 'AMT_INCOME_TOTAL', 'age_years', 'employment_years',
        'credit_application_ratio', 'annuity_credit_ratio', 'income_credit_ratio',
        'ext_source_mean'
    ]
    
    summary_rows = []
    for c in num_cols:
        if c in df.columns:
            s_appr = df.filter(pl.col('REFUSED') == 0)[c].drop_nulls()
            s_ref = df.filter(pl.col('REFUSED') == 1)[c].drop_nulls()
            summary_rows.append({
                'feature': c,
                'approved_mean': s_appr.mean(),
                'approved_median': s_appr.median(),
                'approved_std': s_appr.std(),
                'refused_mean': s_ref.mean(),
                'refused_median': s_ref.median(),
                'refused_std': s_ref.std(),
                'diff_mean_pct': ((s_ref.mean() - s_appr.mean()) / (s_appr.mean() + 1e-9)) * 100
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(output_dir, "eda_summary.csv"), index=False)
    summary_df.to_csv(os.path.join(reports_dir, "eda_summary.csv"), index=False)
    print("Saved eda_summary.csv")

    # -------------------------------------------------------------
    # 3. Numerical Feature Distributions
    # -------------------------------------------------------------
    print("Generating Chart 2: Key Numerical Feature Distributions...")
    sample_df = df.sample(n=min(100000, total_rows), seed=42).to_pandas()
    sample_df['Status'] = sample_df['REFUSED'].map({0: 'Approved', 1: 'Refused'})
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 3a. AMT_CREDIT
    sns.kdeplot(data=sample_df, x='AMT_CREDIT', hue='Status', common_norm=False,
                palette={'Approved': '#2ecc71', 'Refused': '#e74c3c'}, ax=axes[0, 0], fill=True, alpha=0.3)
    axes[0, 0].set_title("Credit Amount (AMT_CREDIT) Distribution", fontsize=12, fontweight='bold')
    axes[0, 0].set_xlim(0, 1.2e6)
    axes[0, 0].set_xlabel("Loan Credit Amount ($)")
    
    # 3b. CNT_PAYMENT
    sns.boxplot(data=sample_df, x='Status', y='CNT_PAYMENT',
                palette={'Approved': '#2ecc71', 'Refused': '#e74c3c'}, ax=axes[0, 1], width=0.4)
    axes[0, 1].set_title("Loan Term / Payment Terms (CNT_PAYMENT)", fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel("Number of Payments (Months)")
    axes[0, 1].set_ylim(0, 60)
    
    # 3c. credit_application_ratio
    sns.kdeplot(data=sample_df[sample_df['credit_application_ratio'].between(0.5, 2.0)],
                x='credit_application_ratio', hue='Status', common_norm=False,
                palette={'Approved': '#2ecc71', 'Refused': '#e74c3c'}, ax=axes[1, 0], fill=True, alpha=0.3)
    axes[1, 0].set_title("Credit-to-Application Ratio (Credit / Application)", fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Ratio")
    
    # 3d. ext_source_mean
    sns.kdeplot(data=sample_df.dropna(subset=['ext_source_mean']),
                x='ext_source_mean', hue='Status', common_norm=False,
                palette={'Approved': '#2ecc71', 'Refused': '#e74c3c'}, ax=axes[1, 1], fill=True, alpha=0.3)
    axes[1, 1].set_title("External Bureau Score Average (ext_source_mean)", fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel("Bureau Score (Higher = Lower Risk)")
    
    plt.suptitle("Key Numerical Risk Driver Distributions by Target Class", fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "numerical_distributions.png"))
    fig.savefig(os.path.join(output_dir, "numerical_distributions.png"))
    plt.close(fig)

    # -------------------------------------------------------------
    # 4. Categorical Feature Refusal Rates
    # -------------------------------------------------------------
    print("Generating Chart 3: Categorical Feature Refusal Rates...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    
    cat_pairs = [
        ('NAME_CONTRACT_TYPE', 'Contract Type', axes[0, 0]),
        ('NAME_PORTFOLIO', 'Portfolio Type', axes[0, 1]),
        ('CHANNEL_TYPE', 'Application Channel', axes[1, 0]),
        ('NAME_CLIENT_TYPE', 'Client Type', axes[1, 1])
    ]
    
    for col, title, ax in cat_pairs:
        grp = df.group_by(col).agg([
            pl.len().alias('count'),
            (pl.col('REFUSED') == 1).sum().alias('refused_count'),
            pl.col('REFUSED').mean().alias('refusal_rate')
        ]).sort('count', descending=True).head(6).to_pandas()
        
        grp['refusal_pct'] = grp['refusal_rate'] * 100
        bars = ax.barh(grp[col].astype(str), grp['refusal_pct'], color=ACCENT_COLOR, edgecolor='black', alpha=0.85)
        ax.set_title(f"Refusal Rate by {title}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Refusal Rate (%)")
        ax.set_xlim(0, max(grp['refusal_pct'].max() * 1.25, 45))
        for bar in bars:
            w = bar.get_width()
            ax.annotate(f"{w:.1f}%", xy=(w, bar.get_y() + bar.get_height() / 2),
                        xytext=(5, 0), textcoords="offset points", ha='left', va='center', fontsize=9, fontweight='bold')
        ax.axvline(refusal_rate, color='#e74c3c', linestyle='--', linewidth=1.5, label=f'Avg Refusal ({refusal_rate:.1f}%)')
        ax.legend(loc='lower right', fontsize=9)
    
    plt.suptitle("Refusal Rate Disparities Across Key Categorical Segments", fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "categorical_analysis.png"))
    fig.savefig(os.path.join(output_dir, "categorical_analysis.png"))
    plt.close(fig)

    # -------------------------------------------------------------
    # 5. Correlation Heatmap
    # -------------------------------------------------------------
    print("Generating Chart 4: Correlation Heatmap...")
    corr_features = [
        'REFUSED', 'AMT_CREDIT', 'AMT_APPLICATION', 'AMT_ANNUITY',
        'CNT_PAYMENT', 'AMT_INCOME_TOTAL', 'age_years', 'credit_application_ratio',
        'annuity_credit_ratio', 'income_credit_ratio', 'ext_source_mean'
    ]
    sub_df = df.select([c for c in corr_features if c in df.columns]).to_pandas()
    corr_matrix = sub_df.corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.4, vmax=0.4,
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Pearson Correlation'})
    ax.set_title("Correlation Matrix of Numerical & Engineered Features vs. REFUSED", fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "correlation_heatmap.png"))
    fig.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
    plt.close(fig)

    # -------------------------------------------------------------
    # 6. Time-Trend Analysis (DAYS_DECISION & OOT Logic)
    # -------------------------------------------------------------
    print("Generating Chart 5: Time-Trend Analysis & Concept Drift...")
    # Group DAYS_DECISION into 30-day buckets (monthly windows)
    time_df = df.select(['DAYS_DECISION', 'REFUSED']).with_columns(
        ((pl.col('DAYS_DECISION') / 30).floor() * 30).alias('decision_bucket')
    ).group_by('decision_bucket').agg([
        pl.len().alias('count'),
        pl.col('REFUSED').mean().alias('refusal_rate')
    ]).filter(pl.col('decision_bucket') >= -1000).sort('decision_bucket').to_pandas()
    
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()
    
    color1 = '#2c3e50'
    color2 = '#e74c3c'
    
    ax2.bar(time_df['decision_bucket'], time_df['count'] / 1000, width=25, alpha=0.25, color=color1, label='Volume (x1000)')
    ax1.plot(time_df['decision_bucket'], time_df['refusal_rate'] * 100, color=color2, linewidth=2.5, marker='o', markersize=4, label='Refusal Rate (%)')
    
    # Highlight Out-of-Time Cutoff at DAYS_DECISION = -209
    ax1.axvline(-209, color='#8e44ad', linestyle='--', linewidth=2, label='OOT Holdout Cutoff (Day -209)')
    ax1.axvspan(-209, 0, color='#9b59b6', alpha=0.12, label='OOT Test Window (Most Recent 10%)')
    
    ax1.set_title("Chronological Refusal Rate Trend and Volume Over Time (DAYS_DECISION)", fontsize=13, fontweight='bold')
    ax1.set_xlabel("Days Before Current Application (0 = Present Day, -1000 = ~3 Years Prior)", fontsize=11)
    ax1.set_ylabel("Refusal Rate (%)", color=color2, fontsize=11, fontweight='bold')
    ax2.set_ylabel("Application Volume (Thousands)", color=color1, fontsize=11)
    
    ax1.set_ylim(0, 50)
    ax1.legend(loc='upper left', fontsize=10)
    ax2.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "refusal_rate_time_trend.png"))
    fig.savefig(os.path.join(output_dir, "refusal_rate_time_trend.png"))
    plt.close(fig)

    # -------------------------------------------------------------
    # 7. Yield Group & Risk Pricing Analysis
    # -------------------------------------------------------------
    print("Generating Chart 6: Yield Group Refusal Analysis...")
    yield_df = df.group_by('NAME_YIELD_GROUP').agg([
        pl.len().alias('count'),
        pl.col('REFUSED').mean().alias('refusal_rate')
    ]).sort('refusal_rate', descending=True).to_pandas()
    
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(yield_df['NAME_YIELD_GROUP'].astype(str), yield_df['refusal_rate'] * 100,
                  color=['#c0392b', '#d35400', '#e67e22', '#27ae60', '#2980b9'], edgecolor='black', width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title("Loan Refusal Rate by Internal Pricing Yield Group", fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel("Refusal Rate (%)", fontsize=11)
    ax.set_ylim(0, max(yield_df['refusal_rate'] * 100) * 1.25)
    ax.axhline(refusal_rate, color='black', linestyle=':', label=f'Baseline ({refusal_rate:.1f}%)')
    ax.legend(loc='upper right')
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "yield_group_refusal.png"))
    fig.savefig(os.path.join(output_dir, "yield_group_refusal.png"))
    plt.close(fig)

    print("EDA completed successfully! All charts and summary tables saved to reports/ and output/.")
    return summary_df

if __name__ == "__main__":
    run_eda()
