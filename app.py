from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ai_assistant import ask_database, generate_retention_playbook

st.set_page_config(
    page_title="Customer Churn & MRR at Risk",
    layout="wide",
)

# Subtle corporate BI styling (clean light cards, tighter spacing)
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 14px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.65rem;
            color: #0F172A;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent

NAVY = "#1E3A8A"
SLATE_BLUE = "#3B82F6"
MUTED_SLATE = "#64748B"
CRIMSON = "#B91C1C"
AMBER = "#D97706"
TEAL = "#0F766E"

CHART_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Segoe UI, Inter, sans-serif", color="#1E293B", size=12),
    margin=dict(l=20, r=20, t=48, b=20),
    title_font=dict(size=15, color="#0F172A"),
)


@st.cache_data
def load_data() -> pd.DataFrame:
    preds = pd.read_csv(BASE_DIR / "outputs" / "churn_predictions.csv")
    raw = pd.read_csv(
        BASE_DIR / "data" / "telco.csv",
        usecols=["customerID", "PaymentMethod", "TechSupport"],
    )
    df = preds.merge(raw, on="customerID", how="left")
    df["ChurnLabel"] = df["Churn"].map({0: "Retained", 1: "Churned"})
    df["SegmentLabel"] = df["segment"].map(
        {
            0: "Seg 0: Low-Bill Early",
            1: "Seg 1: High-Bill Loyalist",
            2: "Seg 2: High-Bill Early (At Risk)",
            3: "Seg 3: Low-Bill Loyalist",
        }
    )
    return df


df = load_data()

# --- Sidebar Filters ---
st.sidebar.header("Filters & Risk Controls")

contracts = st.sidebar.multiselect(
    "Contract Type",
    options=sorted(df["Contract"].unique()),
    default=sorted(df["Contract"].unique()),
)
internet = st.sidebar.multiselect(
    "Internet Service",
    options=sorted(df["InternetService"].unique()),
    default=sorted(df["InternetService"].unique()),
)
tenure_order = ["0-12m", "13-24m", "25-48m", "49+m"]
tenures = st.sidebar.multiselect(
    "Tenure Bucket",
    options=tenure_order,
    default=tenure_order,
)
payments = st.sidebar.multiselect(
    "Payment Method",
    options=sorted(df["PaymentMethod"].dropna().unique()),
    default=sorted(df["PaymentMethod"].dropna().unique()),
)
risk_threshold = st.sidebar.slider(
    "High-Risk Churn Probability Threshold",
    min_value=0.30,
    max_value=0.90,
    value=0.60,
    step=0.05,
    help="Active customers with churn_prob >= threshold are counted in Revenue at Risk.",
)

with st.sidebar.expander("AI Assistant Settings"):
    gemini_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        help="Leave blank to use the built-in rule-based & SQL fallback.",
    )

filtered = df[
    df["Contract"].isin(contracts)
    & df["InternetService"].isin(internet)
    & df["tenure_bucket"].isin(tenures)
    & df["PaymentMethod"].isin(payments)
].copy()

if filtered.empty:
    st.warning("No customers match the current filter selection. Adjust filters in the sidebar.")
    st.stop()

# --- Header ---
st.title("Customer Churn & Revenue-at-Risk Dashboard")
st.caption("Subscription churn breakdown, K-Means segments, and active accounts flagged for retention (n = 7,032).")

# --- KPI Row ---
total_customers = len(filtered)
churn_rate = filtered["Churn"].mean() * 100
total_mrr = filtered["MonthlyCharges"].sum()
mrr_lost = filtered.loc[filtered["Churn"] == 1, "MonthlyCharges"].sum()

active = filtered[filtered["Churn"] == 0]
high_risk_active = active[active["churn_prob"] >= risk_threshold]
rev_at_risk = high_risk_active["MonthlyCharges"].sum()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Customers", f"{total_customers:,}")
k2.metric("Churn Rate", f"{churn_rate:.1f}%", f"{int(filtered['Churn'].sum()):,} churned", delta_color="inverse")
k3.metric("Total MRR", f"${total_mrr:,.0f}")
k4.metric("MRR Lost to Churn", f"${mrr_lost:,.0f}", f"{(mrr_lost / total_mrr * 100):.1f}% of MRR", delta_color="inverse")
k5.metric(
    f"MRR at Risk (p >= {risk_threshold:.2f})",
    f"${rev_at_risk:,.0f}",
    f"{len(high_risk_active):,} active (${rev_at_risk * 12 / 1000:,.0f}K/yr)",
    delta_color="inverse",
)

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(
    ["Executive Overview", "Customer Segments (K-Means)", "High-Risk Retention List", "Ask Your Data (AI SQL)"]
)

with tab1:
    c1, c2 = st.columns(2)

    # Chart 1: Contract Type Churn & Lost MRR
    contract_summary = (
        filtered.groupby("Contract", as_index=False)
        .agg(
            customers=("customerID", "count"),
            churn_pct=("Churn", lambda x: round(x.mean() * 100, 1)),
            mrr_lost=("MonthlyCharges", lambda x: round(x[filtered.loc[x.index, "Churn"] == 1].sum(), 2)),
        )
        .sort_values("churn_pct", ascending=False)
    )
    fig_contract = px.bar(
        contract_summary,
        x="Contract",
        y="churn_pct",
        text="churn_pct",
        hover_data={"customers": ":,", "mrr_lost": ":$,.0f"},
        title="Churn Rate (%) by Contract Type",
        labels={"churn_pct": "Churn Rate (%)", "Contract": ""},
    )
    fig_contract.update_traces(
        marker_color=[CRIMSON if v >= 30 else SLATE_BLUE for v in contract_summary["churn_pct"]],
        texttemplate="%{text:.1f}%",
        textposition="outside",
    )
    fig_contract.update_layout(**CHART_LAYOUT, yaxis_range=[0, max(contract_summary["churn_pct"].max() * 1.2, 10)])
    c1.plotly_chart(fig_contract, use_container_width=True)

    # Chart 2: Tenure Cohort Volume + Churn Rate Combo
    tenure_summary = (
        filtered.groupby("tenure_bucket", as_index=False)
        .agg(customers=("customerID", "count"), churn_pct=("Churn", lambda x: round(x.mean() * 100, 1)))
    )
    tenure_summary["tenure_bucket"] = pd.Categorical(tenure_summary["tenure_bucket"], categories=tenure_order, ordered=True)
    tenure_summary = tenure_summary.sort_values("tenure_bucket")

    fig_tenure = make_subplots(specs=[[{"secondary_y": True}]])
    fig_tenure.add_trace(
        go.Bar(x=tenure_summary["tenure_bucket"], y=tenure_summary["customers"], name="Customers", marker_color="#CBD5E1"),
        secondary_y=False,
    )
    fig_tenure.add_trace(
        go.Scatter(
            x=tenure_summary["tenure_bucket"],
            y=tenure_summary["churn_pct"],
            name="Churn Rate (%)",
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in tenure_summary["churn_pct"]],
            textposition="top center",
            line=dict(color=CRIMSON, width=3),
            marker=dict(size=8, color=CRIMSON),
        ),
        secondary_y=True,
    )
    fig_tenure.update_layout(**CHART_LAYOUT, title="Customer Volume & Churn Rate by Tenure Cohort", legend=dict(orientation="h", y=-0.18, x=0))
    fig_tenure.update_yaxes(title_text="Customers", secondary_y=False, showgrid=False)
    fig_tenure.update_yaxes(title_text="Churn Rate (%)", secondary_y=True, range=[0, 60], gridcolor="#E2E8F0")
    c2.plotly_chart(fig_tenure, use_container_width=True)

    c3, c4 = st.columns(2)

    # Chart 3: Payment Method
    pay_summary = (
        filtered.groupby("PaymentMethod", as_index=False)
        .agg(customers=("customerID", "count"), churn_pct=("Churn", lambda x: round(x.mean() * 100, 1)))
        .sort_values("churn_pct", ascending=True)
    )
    fig_pay = px.bar(
        pay_summary,
        y="PaymentMethod",
        x="churn_pct",
        orientation="h",
        text="churn_pct",
        title="Churn Rate (%) by Payment Method",
        labels={"churn_pct": "Churn Rate (%)", "PaymentMethod": ""},
    )
    fig_pay.update_traces(
        marker_color=[CRIMSON if v >= 30 else NAVY for v in pay_summary["churn_pct"]],
        texttemplate="%{text:.1f}%",
        textposition="outside",
    )
    fig_pay.update_layout(**CHART_LAYOUT, xaxis_range=[0, max(pay_summary["churn_pct"].max() * 1.2, 10)])
    c3.plotly_chart(fig_pay, use_container_width=True)

    # Chart 4: Tech Support Impact
    tech_summary = (
        filtered.groupby("TechSupport", as_index=False)
        .agg(customers=("customerID", "count"), churn_pct=("Churn", lambda x: round(x.mean() * 100, 1)))
        .sort_values("churn_pct", ascending=True)
    )
    fig_tech = px.bar(
        tech_summary,
        y="TechSupport",
        x="churn_pct",
        orientation="h",
        text="churn_pct",
        title="Churn Rate (%) by Tech Support Add-On",
        labels={"churn_pct": "Churn Rate (%)", "TechSupport": ""},
    )
    fig_tech.update_traces(
        marker_color=[TEAL if v < 20 else AMBER for v in tech_summary["churn_pct"]],
        texttemplate="%{text:.1f}%",
        textposition="outside",
    )
    fig_tech.update_layout(**CHART_LAYOUT, xaxis_range=[0, max(tech_summary["churn_pct"].max() * 1.2, 10)])
    c4.plotly_chart(fig_tech, use_container_width=True)

with tab2:
    st.subheader("K-Means Customer Segments (Tenure vs. Monthly Charges)")
    sample_df = filtered.sample(min(len(filtered), 2000), random_state=42)
    seg_colors = {
        "Seg 0: Low-Bill Early": MUTED_SLATE,
        "Seg 1: High-Bill Loyalist": NAVY,
        "Seg 2: High-Bill Early (At Risk)": CRIMSON,
        "Seg 3: Low-Bill Loyalist": TEAL,
    }
    fig_seg = px.scatter(
        sample_df,
        x="tenure",
        y="MonthlyCharges",
        color="SegmentLabel",
        color_discrete_map=seg_colors,
        size="churn_prob",
        hover_data=["customerID", "Contract", "InternetService", "ChurnLabel", "churn_prob"],
        title="Customer Clusters (bubble size = predicted churn probability)",
        labels={"tenure": "Tenure (Months)", "MonthlyCharges": "Monthly Charges ($)", "SegmentLabel": "Segment"},
        opacity=0.72,
    )
    fig_seg.update_layout(**CHART_LAYOUT)
    st.plotly_chart(fig_seg, use_container_width=True)

    seg_table = (
        filtered.groupby("SegmentLabel", as_index=False)
        .agg(
            Customers=("customerID", "count"),
            Avg_Tenure_Months=("tenure", "mean"),
            Avg_Monthly_Charges=("MonthlyCharges", "mean"),
            Churn_Rate_Pct=("Churn", lambda x: x.mean() * 100),
            Monthly_MRR_at_Risk=(
                "MonthlyCharges",
                lambda x: x[(filtered.loc[x.index, "Churn"] == 0) & (filtered.loc[x.index, "churn_prob"] >= risk_threshold)].sum(),
            ),
        )
        .round(1)
    )
    st.dataframe(seg_table, use_container_width=True, hide_index=True)

with tab3:
    st.subheader(f"Active High-Risk Customers (Churn = 0 & churn_prob >= {risk_threshold:.2f})")
    action_df = (
        high_risk_active[
            ["customerID", "Contract", "InternetService", "PaymentMethod", "TechSupport", "tenure", "MonthlyCharges", "churn_prob", "SegmentLabel"]
        ]
        .sort_values(["churn_prob", "MonthlyCharges"], ascending=[False, False])
        .reset_index(drop=True)
    )
    st.write(f"Showing **{len(action_df):,}** active customers representing **${action_df['MonthlyCharges'].sum():,.2f}/mo** in MRR at risk.")
    st.dataframe(
        action_df.style.background_gradient(subset=["churn_prob"], cmap="OrRd"),
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = action_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download High-Risk Retention List (CSV)",
        data=csv_bytes,
        file_name="high_risk_retention_list.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("AI Retention Playbook Generator")
    if not action_df.empty:
        selected_id = st.selectbox(
            "Select a high-risk customer to generate a tailored retention plan:",
            options=action_df["customerID"].tolist(),
        )
        if st.button("Generate Retention Plan", type="primary"):
            cust_row = action_df.loc[action_df["customerID"] == selected_id].iloc[0]
            playbook_md, mode_used = generate_retention_playbook(cust_row, api_key=gemini_api_key)
            st.caption(f"Engine: {mode_used}")
            st.markdown(playbook_md)

with tab4:
    st.subheader("Ask Your Data (Natural Language to SQL)")
    st.caption("Ask a question in plain English to query `data/telco.db` (read-only SQLite).")

    sample_questions = [
        "Which payment method has the highest churn rate and lost MRR?",
        "Compare churn rate by contract type",
        "How does churn vary by tenure group?",
        "What is the churn rate by internet service?",
        "How much does tech support reduce churn?",
    ]
    preset = st.selectbox("Sample questions:", ["Custom question..."] + sample_questions)
    default_q = "" if preset == "Custom question..." else preset
    user_question = st.text_input("Your question:", value=default_q, placeholder="e.g. Which contract type loses the most MRR?")

    if st.button("Run Query", type="primary") and user_question.strip():
        try:
            res = ask_database(user_question.strip(), BASE_DIR / "data" / "telco.db", api_key=gemini_api_key)
            st.caption(f"Engine: {res['mode']}")
            st.code(res["sql"], language="sql")
            st.dataframe(res["df"], use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Query failed: {exc}")
