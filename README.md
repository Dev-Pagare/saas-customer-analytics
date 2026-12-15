# Customer Churn & Revenue-at-Risk Analysis

**Live Interactive Dashboard:** https://saas-customer-analytics-kqkgbop99cvahc6dojvvsg.streamlit.app/

Analysis of customer churn drivers, subscriber segmentation, and monthly recurring revenue (MRR) at risk using **SQL (SQLite)**, **Python (Pandas, Scikit-learn, Seaborn)**, **Power BI**, and **Streamlit**.

*Dataset: IBM Telco Customer Churn (`data/telco.csv`, 7,043 raw rows -> 7,032 rows after removing 11 blank `TotalCharges` entries), used as a recurring-revenue subscription proxy.*

## Key Numbers

- **Customer Base:** 7,032 (`26.58%` overall churn; 1,869 churned)
- **Total MRR:** \$455,661.00 | **MRR Lost to Churn:** \$139,130.85/month (`30.5%` of MRR)
- **High-Risk Active Accounts (`churn_prob >= 0.60`):** 321 customers (`6.2%` of active base)
- **Monthly Revenue at Risk:** **\$23,787.85/month** (**\$285,454.20/year**)

## Main Findings

1. **Contract & Payment Friction:**
   - Month-to-month contracts churn at **42.7%** (vs. **11.3%** for 1-year and **2.8%** for 2-year) and account for **\$120,847.10/mo** (86.9%) of lost MRR.
   - Electronic check users churn at **45.3%** (\$84,288.75/mo lost), compared to **15.3%** for automatic credit card and **16.7%** for automatic bank transfer.
   - Customers on *Month-to-month + Electronic check + No Tech Support* (1,503 accounts) churn at **58.4%** (\$68,458.05/mo lost).

2. **Tenure & Spend Segments (K-Means, `k = 4`):**
   - Churn is highest in the first 12 months (**47.7%**) and drops to **9.5%** after 49+ months.
   - **Segment 2** (2,200 customers; avg tenure `14.8m`, avg bill `\$81.2/mo`) has a **49.2%** churn rate, vs. **4.8%** for **Segment 3** (avg tenure `54.1m`, avg bill `\$34.0/mo`).

![EDA Churn Overview](outputs/eda_churn_overview.png)

3. **Churn Prediction & Drivers:**
   - **Balanced Logistic Regression:** `0.835` ROC-AUC, `0.80` churn recall, `0.61` F1 (best for broad retention campaigns).
   - **Random Forest (Default):** `0.819` ROC-AUC, `0.51` churn recall, `0.63` precision (fewer false positives for high-touch outreach).
   - **Random Forest (Balanced):** `0.821` ROC-AUC, `0.66` churn recall, `0.61` F1.
   - Top predictors: `TotalCharges`, `tenure`, `MonthlyCharges`, `InternetService_Fiber optic`, and `PaymentMethod_Electronic check`.
   - 5-fold `StratifiedKFold` out-of-fold probabilities are saved to `outputs/churn_predictions.csv` to avoid data leakage.

![Top 12 Churn Predictors](outputs/feature_importance.png)

## Retention Recommendations

1. **Auto-Pay Migration:** Offer a small one-time bill credit (\$10–\$15) to move Electronic check users onto automatic credit card or bank transfer.
2. **Annual Contract & Support Bundles for Segment 2:** Target high-bill, early-tenure users (`\$81.2/mo`, `< 15m`) with 1-year contract incentives and Tech Support (customers with Tech Support churn at **15.2%** vs. **41.6%** without).
3. **Prioritize the 321 High-Risk Active Accounts:** Export the `churn_prob >= 0.60` list from the dashboard sorted by `MonthlyCharges` to protect **\$23.8K/month** in MRR first.

## Project Files

```text
├── app.py                           # Interactive Streamlit + Plotly dashboard
├── data/
│   ├── telco.csv                    # Raw dataset
│   └── telco.db                     # SQLite database (git-ignored)
├── notebooks/
│   └── 01_churn_eda_and_sql.ipynb   # SQL, EDA, K-Means, ML, and MRR-at-risk notebook
├── outputs/
│   ├── churn_predictions.csv        # Out-of-fold churn probabilities & segments
│   ├── eda_churn_overview.png       # Contract, tenure, and monthly charges charts
│   ├── feature_importance.png       # Top 12 Random Forest features
│   └── saas_churn_dashboard.pbix    # Power BI Desktop dashboard
├── sql/
│   └── churn_analysis.sql           # Standalone SQLite queries
├── requirements.txt
└── README.md
```

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or open `notebooks/01_churn_eda_and_sql.ipynb` in Jupyter, and `outputs/saas_churn_dashboard.pbix` in Power BI Desktop.
