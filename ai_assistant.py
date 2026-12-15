import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

SCHEMA_SUMMARY = """
Table: customers (7,032 rows)
Columns:
- customerID (TEXT)
- gender (TEXT: 'Male', 'Female')
- SeniorCitizen (INTEGER: 0 or 1)
- Partner (TEXT: 'Yes', 'No')
- Dependents (TEXT: 'Yes', 'No')
- tenure (INTEGER: months, 1-72)
- PhoneService (TEXT: 'Yes', 'No')
- MultipleLines (TEXT)
- InternetService (TEXT: 'DSL', 'Fiber optic', 'No')
- OnlineSecurity (TEXT: 'Yes', 'No', 'No internet service')
- OnlineBackup (TEXT)
- DeviceProtection (TEXT)
- TechSupport (TEXT: 'Yes', 'No', 'No internet service')
- StreamingTV (TEXT)
- StreamingMovies (TEXT)
- Contract (TEXT: 'Month-to-month', 'One year', 'Two year')
- PaperlessBilling (TEXT: 'Yes', 'No')
- PaymentMethod (TEXT: 'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)')
- MonthlyCharges (REAL)
- TotalCharges (REAL)
- Churn (INTEGER: 1 = Churned, 0 = Retained)
""".strip()


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.5-flash") -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def get_api_key(user_key: str = "") -> str:
    return (user_key or os.environ.get("GEMINI_API_KEY", "")).strip()


def generate_retention_playbook(row: pd.Series, api_key: str = "") -> tuple[str, str]:
    """Return (markdown_playbook, mode_used)."""
    key = get_api_key(api_key)
    customer_ctx = (
        f"Customer ID: {row['customerID']}\n"
        f"Contract: {row['Contract']}\n"
        f"Internet Service: {row['InternetService']}\n"
        f"Payment Method: {row['PaymentMethod']}\n"
        f"Tech Support: {row['TechSupport']}\n"
        f"Tenure: {row['tenure']} months\n"
        f"Monthly Charges: ${row['MonthlyCharges']:.2f}\n"
        f"Predicted Churn Probability: {row['churn_prob']:.1%}\n"
        f"Segment: {row['SegmentLabel']}"
    )

    if key:
        prompt = f"""You are a senior SaaS/telecom retention analyst. Given this active high-risk customer's profile, write a concise, practical retention plan in Markdown with 3 sections:
1. **Risk Diagnosis** (2-3 bullets explaining why they are at risk based on their attributes)
2. **Recommended Offer** (specific incentive tailored to their contract, payment method, and support status)
3. **Outreach Draft** (short, polite 3-4 sentence email/SMS ready to send)

Customer Profile:
{customer_ctx}"""
        try:
            return _call_gemini(prompt, key), "Gemini AI"
        except Exception:
            pass

    # Deterministic rule-based fallback
    reasons = []
    offers = []
    if row["Contract"] == "Month-to-month":
        reasons.append("On a **Month-to-month** contract (42.7% baseline churn, no lock-in).")
        offers.append("Offer a **15% discount for 6 months** to upgrade to a 1-Year contract.")
    if row["PaymentMethod"] == "Electronic check":
        reasons.append("Pays via **Electronic check** (45.3% churn vs. ~15-17% on auto-pay).")
        offers.append("Provide a **$15 one-time bill credit** for switching to Auto-Pay (card or bank transfer).")
    if row["TechSupport"] == "No":
        reasons.append("Lacks **Tech Support** add-on (41.6% churn vs. 15.2% with support).")
        offers.append("Include **3 months of free Tech Support** + proactive onboarding check-in.")
    if row["InternetService"] == "Fiber optic":
        reasons.append("Uses **Fiber optic** ($91.50 avg MRR, 41.9% churn — high price sensitivity).")
    if row["tenure"] <= 12:
        reasons.append(f"Early-tenure account (**{int(row['tenure'])} months**; 0-12m cohort churns at 47.7%).")

    if not reasons:
        reasons.append(f"Elevated model risk score (**{row['churn_prob']:.1%}**) at **${row['MonthlyCharges']:.2f}/mo**.")
    if not offers:
        offers.append("Schedule a proactive account review with a loyalty rate-lock for 12 months.")

    email_draft = (
        f"Hi there,\n\n"
        f"Thank you for being with us for {int(row['tenure'])} months. As a valued subscriber on our "
        f"{row['InternetService']} plan, we'd love to help you get more value from your ${row['MonthlyCharges']:.2f}/mo plan. "
        f"We've unlocked an exclusive loyalty offer for your account—reply to this message or click below to claim it in 30 seconds."
    )

    md = (
        "#### 1. Risk Diagnosis\n"
        + "\n".join(f"- {r}" for r in reasons)
        + "\n\n#### 2. Recommended Offer\n"
        + "\n".join(f"- {o}" for o in offers)
        + f"\n\n#### 3. Outreach Draft\n> {email_draft}"
    )
    return md, "Rule-Based Engine (add GEMINI_API_KEY in sidebar for custom LLM copy)"


def _sanitize_sql(sql_text: str) -> str:
    cleaned = re.sub(r"```sql|```", "", sql_text, flags=re.IGNORECASE).strip().rstrip(";")
    if not re.match(r"^\s*(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise ValueError("Only read-only SELECT queries are permitted.")
    forbidden = r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|PRAGMA|REPLACE)\b"
    if re.search(forbidden, cleaned, flags=re.IGNORECASE):
        raise ValueError("Mutating SQL keywords are not allowed.")
    return cleaned


def _fallback_nl_to_sql(question: str) -> str:
    q = question.lower()
    if "payment" in q:
        return """
SELECT PaymentMethod, COUNT(*) AS customers,
       ROUND(AVG(Churn)*100, 1) AS churn_pct,
       ROUND(SUM(CASE WHEN Churn=1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_pct DESC
""".strip()
    if "internet" in q or "fiber" in q or "dsl" in q:
        return """
SELECT InternetService, COUNT(*) AS customers,
       ROUND(AVG(Churn)*100, 1) AS churn_pct,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
FROM customers
GROUP BY InternetService
ORDER BY churn_pct DESC
""".strip()
    if "tech" in q or "support" in q:
        return """
SELECT TechSupport, COUNT(*) AS customers,
       ROUND(AVG(Churn)*100, 1) AS churn_pct
FROM customers
GROUP BY TechSupport
ORDER BY churn_pct DESC
""".strip()
    if "tenure" in q or "month" in q:
        return """
SELECT CASE
           WHEN tenure <= 12 THEN '0-12 Months'
           WHEN tenure <= 24 THEN '13-24 Months'
           WHEN tenure <= 48 THEN '25-48 Months'
           ELSE '49+ Months'
       END AS tenure_group,
       COUNT(*) AS customers,
       ROUND(AVG(Churn)*100, 1) AS churn_pct,
       ROUND(SUM(CASE WHEN Churn=1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost
FROM customers
GROUP BY tenure_group
ORDER BY churn_pct DESC
""".strip()
    return """
SELECT Contract, COUNT(*) AS customers,
       ROUND(AVG(Churn)*100, 1) AS churn_pct,
       ROUND(SUM(CASE WHEN Churn=1 THEN MonthlyCharges ELSE 0 END), 2) AS mrr_lost
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC
""".strip()


def ensure_sqlite_db(db_path: Path, csv_path: Optional[Path] = None) -> None:
    """Create SQLite customers table from telco.csv if telco.db is missing (e.g. on Streamlit Cloud)."""
    if db_path.exists():
        return
    src_csv = csv_path or (db_path.parent / "telco.csv")
    if not src_csv.exists():
        raise FileNotFoundError(f"Missing both {db_path} and {src_csv}")
    df = pd.read_csv(src_csv)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        df.to_sql("customers", con, if_exists="replace", index=False)
    finally:
        con.close()


def ask_database(question: str, db_path: Path, api_key: str = "") -> dict:
    """Translate natural language question to SQLite SELECT, run read-only, and return results."""
    ensure_sqlite_db(db_path)
    key = get_api_key(api_key)
    mode = "Local SQL Pattern Matcher (add GEMINI_API_KEY for arbitrary questions)"
    sql_query: Optional[str] = None

    if key:
        prompt = f"""Convert this analytics question into a single valid SQLite SELECT query for the table below.
Return ONLY the SQL query with no explanation or markdown.

{SCHEMA_SUMMARY}

Question: {question}"""
        try:
            raw_sql = _call_gemini(prompt, key)
            sql_query = _sanitize_sql(raw_sql)
            mode = "Gemini AI -> SQLite"
        except Exception as exc:
            sql_query = _fallback_nl_to_sql(question)
            mode = f"Fallback SQL (Gemini unavailable: {exc})"
    else:
        sql_query = _fallback_nl_to_sql(question)

    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        result_df = pd.read_sql(sql_query, con)
    finally:
        con.close()

    return {"sql": sql_query, "df": result_df, "mode": mode}
