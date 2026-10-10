# Feature Engineering Documentation

This document describes the engineered features developed for the **NeoStats Loan Refusal Prediction** ML pipeline, including mathematical formulations, business rationale, and expected impact on predicting loan refusal status (`REFUSED`).

---

## 1. Feature Formulations and Rationale

| Feature Name | Formulation | Domain & Risk Rationale |
| :--- | :--- | :--- |
| **`age_years`** | `-DAYS_BIRTH / 365.25` | Borrower age in years. Younger applicants often face higher refusal rates due to limited credit histories, while mature borrowers typically possess established credit profiles. |
| **`employment_years`** | `-DAYS_EMPLOYED / 365.25` *(with `365243` treated as NaN/pensioner)* | Employment stability in years. Shorter tenure or erratic employment history indicates income volatility, elevating risk of refusal. |
| **`credit_application_ratio`** | `AMT_CREDIT / AMT_APPLICATION` | Ratio of credit granted/offered vs. amount initially applied for. A ratio < 1 indicates the lender trimmed the requested amount; a ratio > 1 indicates refinancing fees or interest capitalizations. Refusal often correlates with severe discrepancies. |
| **`annuity_credit_ratio`** | `AMT_ANNUITY / AMT_CREDIT` | Effective installment payment burden per unit of credit. Higher values imply shorter amortization schedules or steep interest rates, increasing default vulnerability. |
| **`income_credit_ratio`** | `AMT_INCOME_TOTAL / AMT_CREDIT` | Income-to-loan leverage ratio. Applicants with low income relative to requested credit present high credit risk and are significantly more likely to be refused. |
| **`income_annuity_ratio`** | `AMT_INCOME_TOTAL / AMT_ANNUITY` | Debt-service coverage proxy: how many times the total annual income covers a single loan annuity. Lower coverage signals tight liquidity. |
| **`down_payment_rate_calc`** | `AMT_DOWN_PAYMENT / AMT_CREDIT` | Borrower equity commitment in consumer credit. Zero or low down payments reflect lower borrower skin-in-the-game, often leading to stricter refusal rules. |
| **`credit_to_goods_ratio`** | `AMT_CREDIT / AMT_GOODS_PRICE` | Loan-to-value (LTV) ratio for POS/consumer items. Values substantially higher than 1.0 indicate financing fees or accessories rolled in, increasing risk exposure. |
| **`ext_source_mean`** | `mean(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)` | Aggregated external credit score across available credit bureaus. External scores are among the strongest predictors of borrower repayment reliability. |
| **`ext_source_std`** | `std(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)` | Disagreement/variance among external rating agencies. Higher dispersion indicates ambiguous creditworthiness. |

---

## 2. Interaction and Aggregation Features for Modeling

In Phase 3 modeling, we also encode and evaluate:
1. **Decision Time Buckets / Seasonality**: Extracted from `DAYS_DECISION` and `HOUR_APPR_PROCESS_START` to capture lending cycle policy changes.
2. **Contract / Channel Interactions**: Combining `NAME_CONTRACT_TYPE` with `CHANNEL_TYPE` and `NAME_PORTFOLIO` to capture distribution channel risk dynamics.
3. **Yield Group Encodings**: `NAME_YIELD_GROUP` (low, middle, high, low_action, etc.) which directly reflects internal risk pricing assigned to the application.
