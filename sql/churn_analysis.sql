-- =============================================================================
-- Subscription / Telco Customer Churn Analysis (SQLite)
-- Table: customers (7,032 cleaned records from data/telco.csv)
-- =============================================================================

-- 1. Overall Churn KPIs & Monthly Recurring Revenue (MRR) Impact
SELECT
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned_customers,
    ROUND(AVG(Churn) * 100, 2) AS overall_churn_pct,
    ROUND(SUM(MonthlyCharges), 2) AS total_mrr,
    ROUND(SUM(CASE WHEN Churn = 1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost,
    ROUND(SUM(CASE WHEN Churn = 1 THEN MonthlyCharges ELSE 0 END) * 100.0 / SUM(MonthlyCharges), 2) AS pct_mrr_lost
FROM customers;

-- 2. Churn Rate & MRR Lost by Contract Type
SELECT
    Contract,
    COUNT(*) AS customers,
    ROUND(AVG(Churn) * 100, 1) AS churn_pct,
    ROUND(SUM(CASE WHEN Churn = 1 THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_lost
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC;

-- 3. Churn Rate & MRR Lost by Payment Method
SELECT
    PaymentMethod,
    COUNT(*) AS customers,
    ROUND(AVG(Churn) * 100, 1) AS churn_pct,
    ROUND(SUM(CASE WHEN Churn = 1 THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_lost
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_pct DESC;

-- 4. Churn Rate by Internet Service
SELECT
    InternetService,
    COUNT(*) AS customers,
    ROUND(AVG(Churn) * 100, 1) AS churn_pct,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
FROM customers
GROUP BY InternetService
ORDER BY churn_pct DESC;

-- 5. Churn Rate by Tenure Cohort
SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE '49+ Months'
    END AS tenure_group,
    COUNT(*) AS customers,
    ROUND(AVG(Churn) * 100, 1) AS churn_pct,
    ROUND(SUM(CASE WHEN Churn = 1 THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_lost
FROM customers
GROUP BY tenure_group
ORDER BY churn_pct DESC;

-- 6. Impact of Tech Support Add-on on Churn
SELECT
    TechSupport,
    COUNT(*) AS customers,
    ROUND(AVG(Churn) * 100, 1) AS churn_pct
FROM customers
GROUP BY TechSupport
ORDER BY churn_pct DESC;

-- 7. Compound Risk: Month-to-Month + Electronic Check + No Tech Support
SELECT
    CASE
        WHEN Contract = 'Month-to-month'
         AND PaymentMethod = 'Electronic check'
         AND TechSupport = 'No' THEN 'High-Risk Combo'
        ELSE 'All Other Customers'
    END AS risk_profile,
    COUNT(*) AS customers,
    ROUND(AVG(Churn) * 100, 1) AS churn_pct,
    ROUND(SUM(CASE WHEN Churn = 1 THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_lost
FROM customers
GROUP BY risk_profile;
