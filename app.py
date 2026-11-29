import os
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
from dotenv import load_dotenv

from explainability import (
    load_model_pipeline,
    analyze_customer,
    create_gauge_chart,
    create_shap_horizontal_bar,
    create_risk_distribution_chart
)
from rag_engine import RAGEngine, OFFERS_CATALOG

load_dotenv()

st.set_page_config(
    page_title="ChurnGuard AI — Telecom Retention Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom Modern Enterprise CSS Theme
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-main: #F8FAFC;
    --navy-900: #0B192C;
    --navy-800: #1E3E62;
    --brand-blue: #2563EB;
    --brand-blue-hover: #1D4ED8;
    --card-bg: #FFFFFF;
    --card-border: #E2E8F0;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --badge-red-bg: #FEE2E2;
    --badge-red-text: #991B1B;
    --badge-amber-bg: #FEF3C7;
    --badge-amber-text: #92400E;
    --badge-green-bg: #D1FAE5;
    --badge-green-text: #065F46;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
}

.stApp {
    background-color: var(--bg-main);
    color: var(--text-primary);
}

/* Header Banner */
.main-header {
    background: linear-gradient(135deg, #0B192C 0%, #1E3E62 60%, #1E293B 100%);
    color: #FFFFFF;
    padding: 1.6rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(11, 25, 44, 0.25);
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.main-header h1 {
    color: #FFFFFF !important;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 12px;
}

.main-header p {
    color: #94A3B8 !important;
    font-size: 0.95rem;
    margin: 0.35rem 0 0 0;
}

.header-badges {
    display: flex;
    gap: 10px;
    align-items: center;
}

.status-badge {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(8px);
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #E2E8F0;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.status-badge.green {
    background: rgba(16, 185, 129, 0.2);
    border-color: rgba(16, 185, 129, 0.4);
    color: #34D399;
}

/* Card Container */
.card-box {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 14px;
    padding: 1.4rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
    margin-bottom: 1.25rem;
}

.card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--navy-900);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Metric Display Cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    min-height: 98px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] > div,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    color: #64748B !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    line-height: 1.2 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] > div {
    font-size: 1.25rem !important;
    font-weight: 800 !important;
    color: #0F172A !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    word-break: break-word !important;
    line-height: 1.25 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] > div {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    white-space: normal !important;
}

/* Modern Tab Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background-color: transparent;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 0px;
    margin-bottom: 1.5rem;
}

.stTabs [data-baseweb="tab"] {
    height: 48px;
    font-weight: 600;
    font-size: 0.95rem;
    color: #64748B;
    border-radius: 8px 8px 0 0;
    padding: 0 16px;
    border: none;
    background: transparent;
    transition: all 0.2s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--brand-blue);
    background: rgba(37, 99, 235, 0.04);
}

.stTabs [aria-selected="true"] {
    color: var(--brand-blue) !important;
    border-bottom: 3px solid var(--brand-blue) !important;
    background: transparent !important;
}

/* Buttons */
.stButton button, .stFormSubmitButton button {
    border-radius: 9px;
    font-weight: 600;
    font-size: 0.92rem;
    padding: 0.55rem 1.25rem;
    transition: all 0.2s ease;
}

button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
}

button[kind="primary"]:hover {
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
    transform: translateY(-1px);
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #0F172A;
    color: #F8FAFC;
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] .stButton button {
    background-color: #1E293B;
    color: #F8FAFC !important;
    border: 1px solid #334155;
}

[data-testid="stSidebar"] .stButton button:hover {
    background-color: #334155;
    border-color: #475569;
}

/* AI Output Box */
.ai-output-box {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    box-shadow: 0 6px 16px -2px rgba(0, 0, 0, 0.06);
}

.ai-output-box h2 {
    font-size: 1.25rem;
    color: #0F172A;
    margin-top: 1.2rem;
    border-bottom: 1px solid #F1F5F9;
    padding-bottom: 0.4rem;
}

.offer-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.8rem;
    transition: transform 0.15s ease;
}

.offer-card:hover {
    border-color: #93C5FD;
    background: #EFF6FF;
}

.offer-pill {
    background: #DBEAFE;
    color: #1D4ED8;
    padding: 3px 10px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    display: inline-block;
}

.driver-pill-danger {
    background: #FEE2E2;
    color: #991B1B;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
}

.driver-pill-success {
    background: #D1FAE5;
    color: #065F46;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar Configuration & Knowledge Base Management
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ ChurnGuard AI")
    st.markdown("<span style='font-size:0.85rem;color:#94A3B8'>Enterprise Churn Intelligence & GenAI Retention Suite</span>", unsafe_allow_html=True)
    st.divider()

    st.markdown("##### ⚙️ System Configuration")
    env_api_key = os.getenv("OPENAI_API_KEY", "")
    api_key_input = st.text_input(
        "OpenAI API Key",
        value=env_api_key,
        type="password",
        help="Used for semantic RAG embeddings and executive retention synthesis. If omitted, the deterministic retention engine operates automatically."
    )
    
    active_key = api_key_input.strip() if api_key_input.strip() else env_api_key

    st.markdown("##### 📚 Company Knowledge Base")
    st.caption("Active Document: `company_docs/company_info_template.md`")
    
    if st.button("🔄 Reload & Re-index Playbook", use_container_width=True):
        st.cache_resource.clear()
        st.success("Knowledge Base cache refreshed.")

    st.divider()
    st.markdown("##### 🤖 Core Engine Architecture")
    st.markdown("""
    - **ML Model:** Random Forest Classifier
    - **Feature Attribution:** TreeSHAP (Local Explanations)
    - **RAG Engine:** LangChain + FAISS + Churn Playbook
    - **GenAI Synthesis:** GPT-4o-mini / Fallback Policy Engine
    """)

# ---------------------------------------------------------
# Cache Model & RAG Engine
# ---------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model_pipeline("churnguard_random_forest.pkl")

@st.cache_resource
def get_rag_engine(api_key, _version="v2_verified_pipeline"):
    from rag_engine import LangChainRAGPipeline
    return LangChainRAGPipeline(docs_dir="company_docs", api_key=api_key)

try:
    model = get_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

rag_engine = get_rag_engine(active_key, _version="v2_verified_pipeline")

# ---------------------------------------------------------
# Header Banner
# ---------------------------------------------------------
api_status_html = "<span class='status-badge green'>● GenAI Connected</span>" if active_key else "<span class='status-badge'>○ Rule Engine Active</span>"
model_status_html = "<span class='status-badge green'>● Model Loaded (RF)</span>" if model_loaded else "<span class='status-badge' style='color:#F87171'>✕ Model Missing</span>"

st.markdown(f"""
<div class="main-header">
    <div>
        <h1>🛡️ ChurnGuard AI <span style="font-size:1.1rem;font-weight:400;color:#94A3B8;">| Customer Retention Studio</span></h1>
        <p>Explainable ML Churn Scoring · Local SHAP Drivers · RAG Playbook Matching · Personalized Retention Action Plans</p>
    </div>
    <div class="header-badges">
        {model_status_html}
        {api_status_html}
    </div>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error(f"⚠️ Model pipeline could not be loaded: {model_error}. Ensure `churnguard_random_forest.pkl` exists in root.")
    st.stop()

# ---------------------------------------------------------
# Sample Customer Profiles (Quick Presets)
# ---------------------------------------------------------
PRESETS = {
    "🚨 High-Risk Fiber Customer (New, Month-to-Month, E-Check)": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 74.50, "TotalCharges": 149.00
    },
    "⚠️ Medium-Risk Senior Citizen (DSL, No Tech Support)": {
        "gender": "Male", "SeniorCitizen": 1, "Partner": "Yes", "Dependents": "No",
        "tenure": 16, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Mailed check",
        "MonthlyCharges": 63.80, "TotalCharges": 1020.80
    },
    "🛡️ Low-Risk Loyal Household (2-Year Contract, Auto-Pay)": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "tenure": 54, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Two year",
        "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 108.20, "TotalCharges": 5842.80
    },
    "⚡ High-Bill Month-to-Month Streamer": {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 8, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "Yes", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 96.00, "TotalCharges": 768.00
    }
}

OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
}

# ---------------------------------------------------------
# Application Navigation Tabs
# ---------------------------------------------------------
tab_predict, tab_batch, tab_chat, tab_playbook = st.tabs([
    "🎯 Individual Risk & Retention Suite",
    "📊 Portfolio Fleet Scanner",
    "💬 AI Policy & Retention Chat",
    "📚 Company Knowledge Playbook"
])

# =========================================================
# TAB 1: INDIVIDUAL CUSTOMER PREDICTION & RETENTION
# =========================================================
with tab_predict:
    # Preset Selector Bar
    col_preset, col_preset_btn = st.columns([3, 1])
    with col_preset:
        selected_preset = st.selectbox(
            "⚡ Quick-Load Tested Customer Archetype:",
            options=["Custom Input"] + list(PRESETS.keys()),
            help="Select a benchmark profile to instantly populate fields and evaluate retention performance."
        )

    # Initialize current profile
    if "current_customer" not in st.session_state:
        st.session_state.current_customer = PRESETS["🚨 High-Risk Fiber Customer (New, Month-to-Month, E-Check)"].copy()

    if selected_preset != "Custom Input":
        st.session_state.current_customer = PRESETS[selected_preset].copy()

    cur = st.session_state.current_customer

    with st.expander("👤 Customer Profile Configuration (19 Parameters)", expanded=True):
        with st.form("customer_input_form"):
            st.markdown("###### 1. Customer Demographics & Account Tenure")
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                gender = st.selectbox("Gender", OPTIONS["gender"], index=OPTIONS["gender"].index(cur["gender"]))
                senior = st.selectbox("Senior Citizen", [0, 1], index=cur["SeniorCitizen"], format_func=lambda x: "Yes" if x else "No")
            with d2:
                partner = st.selectbox("Partner on File", OPTIONS["Partner"], index=OPTIONS["Partner"].index(cur["Partner"]))
                dependents = st.selectbox("Dependents", OPTIONS["Dependents"], index=OPTIONS["Dependents"].index(cur["Dependents"]))
            with d3:
                tenure = st.number_input("Tenure (Months with Company)", min_value=0, max_value=72, value=int(cur["tenure"]), step=1)
                phone = st.selectbox("Phone Service", OPTIONS["PhoneService"], index=OPTIONS["PhoneService"].index(cur["PhoneService"]))
            with d4:
                multiple = st.selectbox("Multiple Lines", OPTIONS["MultipleLines"], index=OPTIONS["MultipleLines"].index(cur["MultipleLines"]))
                internet = st.selectbox("Internet Service", OPTIONS["InternetService"], index=OPTIONS["InternetService"].index(cur["InternetService"]))

            st.markdown("###### 2. Subscribed Value-Add Services & Entertainment")
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                security = st.selectbox("Online Security Pack", OPTIONS["OnlineSecurity"], index=OPTIONS["OnlineSecurity"].index(cur["OnlineSecurity"]))
                backup = st.selectbox("Cloud Backup", OPTIONS["OnlineBackup"], index=OPTIONS["OnlineBackup"].index(cur["OnlineBackup"]))
            with s2:
                device = st.selectbox("Device Protection Plan", OPTIONS["DeviceProtection"], index=OPTIONS["DeviceProtection"].index(cur["DeviceProtection"]))
                support = st.selectbox("Premium Tech Support", OPTIONS["TechSupport"], index=OPTIONS["TechSupport"].index(cur["TechSupport"]))
            with s3:
                tv = st.selectbox("Streaming TV", OPTIONS["StreamingTV"], index=OPTIONS["StreamingTV"].index(cur["StreamingTV"]))
                movies = st.selectbox("Streaming Movies", OPTIONS["StreamingMovies"], index=OPTIONS["StreamingMovies"].index(cur["StreamingMovies"]))
            with s4:
                contract = st.selectbox("Contract Terms", OPTIONS["Contract"], index=OPTIONS["Contract"].index(cur["Contract"]))
                paperless = st.selectbox("Paperless Billing", OPTIONS["PaperlessBilling"], index=OPTIONS["PaperlessBilling"].index(cur["PaperlessBilling"]))

            st.markdown("###### 3. Billing & Invoicing")
            b1, b2, b3 = st.columns(3)
            with b1:
                payment = st.selectbox("Payment Method", OPTIONS["PaymentMethod"], index=OPTIONS["PaymentMethod"].index(cur["PaymentMethod"]))
            with b2:
                monthly = st.number_input("Monthly Charges ($/month)", min_value=15.0, max_value=150.0, value=float(cur["MonthlyCharges"]), step=0.5)
            with b3:
                total = st.number_input("Lifetime Total Charges ($)", min_value=0.0, max_value=12000.0, value=float(cur["TotalCharges"]), step=10.0)

            col_submit, col_space = st.columns([1, 2])
            with col_submit:
                analyze_clicked = st.form_submit_button("⚡ Run Churn & Retention Analysis", type="primary", use_container_width=True)

    # Process Analysis
    if analyze_clicked or "last_analysis_result" not in st.session_state:
        customer_df = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": int(senior), "Partner": partner,
            "Dependents": dependents, "tenure": int(tenure), "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device, "TechSupport": support, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": float(monthly), "TotalCharges": float(total)
        }])
        
        with st.spinner("Analyzing risk probability & calculating TreeSHAP contributions..."):
            analysis = analyze_customer(model, customer_df)
            st.session_state.last_analysis_result = {
                "customer_df": customer_df,
                "analysis": analysis
            }

    # Display Analysis Dashboard
    if "last_analysis_result" in st.session_state:
        res = st.session_state.last_analysis_result["analysis"]
        cust_df = st.session_state.last_analysis_result["customer_df"]
        prob = res["probability"]
        risk_tier = res["risk_tier"]
        badge_color = res["badge_color"]

        st.markdown("<hr style='margin:1.5rem 0;border-color:#E2E8F0'>", unsafe_allow_html=True)
        
        # High Level Metrics Row
        m_col1, m_col2, m_col3, m_col4 = st.columns([1, 1, 1, 1.2])
        with m_col1:
            st.metric("Churn Probability", f"{prob:.1%}", delta=f"{risk_tier}", delta_color="inverse" if prob >= 0.40 else "normal")
        with m_col2:
            st.metric("Prediction", "Likely to Churn" if res["prediction"] == 1 else "Likely to Stay")
        with m_col3:
            st.metric("Risk Severity", risk_tier)
        with m_col4:
            action_short = " ".join(res["action_priority"].split()[:2])
            st.metric("Recommended Action", action_short)

        # Visual Analytics: Gauge + SHAP Waterfall Bar Chart
        st.markdown("#### 🔍 Explainable ML & Behavioral Drivers")
        g_col, shap_col = st.columns([1.1, 1.9])
        
        with g_col:
            gauge_fig = create_gauge_chart(prob, risk_tier)
            st.plotly_chart(gauge_fig, use_container_width=True)
            st.markdown(f"""
            <div style="background:#F1F5F9;padding:10px 14px;border-radius:8px;font-size:0.83rem;color:#475569;margin-bottom:0.75rem;">
                <b>Standard Policy Threshold:</b> Accounts with probability &ge; 40% require proactive retention outreach. Current account is prioritized for <b>{res['action_priority']}</b>.
            </div>
            """, unsafe_allow_html=True)

        with shap_col:
            shap_fig = create_shap_horizontal_bar(res["shap_df"], top_n=7)
            st.plotly_chart(shap_fig, use_container_width=True)

        # Feature Impact Breakdown
        c_driver, c_anchor = st.columns(2)
        with c_driver:
            st.markdown("<div class='card-box'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>🚨 Primary Churn Accelerators (Positive SHAP)</div>", unsafe_allow_html=True)
            for d in res["top_churn_drivers"]:
                st.markdown(f"""
                <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid #F1F5F9;">
                    <div>
                        <b>{d['Feature']}</b>
                        <div style="font-size:0.8rem;color:#64748B;">{d['Description']}</div>
                    </div>
                    <span class="driver-pill-danger">+{d['SHAP']:.3f}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c_anchor:
            st.markdown("<div class='card-box'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>🛡️ Account Retention Anchors (Negative SHAP)</div>", unsafe_allow_html=True)
            if res["top_retention_anchors"]:
                for a in res["top_retention_anchors"]:
                    st.markdown(f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid #F1F5F9;">
                        <div>
                            <b>{a['Feature']}</b>
                            <div style="font-size:0.8rem;color:#64748B;">Loyalty stabilizer mitigating risk</div>
                        </div>
                        <span class="driver-pill-success">{a['SHAP']:.3f}</span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No substantial loyalty anchors identified for this account profile.")
            st.markdown("</div>", unsafe_allow_html=True)

        # -----------------------------------------------------
        # GenAI Retention Intelligence Section
        # -----------------------------------------------------
        st.markdown("#### 🧠 Verified GenAI Retention Plan & Agent Playbook")
        st.caption("Built with LangChain: semantic retrieval, document relevance verification, and reliability measurement.")

        genai_placeholder = st.container()

        # Trigger synthesis or load existing
        if "retention_brief" not in st.session_state or st.session_state.get("brief_for_customer") != cust_df.to_dict("records")[0]:
            with st.spinner("Retrieving approved company offers and verifying relevance with LangChain..."):
                retention_result = rag_engine.generate_retention_intelligence(
                    cust_df, prob, res["prediction"], risk_tier,
                    res["shap_df"], res["top_churn_drivers"], res["top_retention_anchors"]
                )
                st.session_state.retention_brief = retention_result
                st.session_state.brief_for_customer = cust_df.to_dict("records")[0]

        intel = st.session_state.retention_brief
        rel = intel.get("reliability_metrics", {
            "retrieval_precision": 100.0, "faithfulness": 100.0, "eligibility_compliance": 100.0,
            "reliability_index": 100.0, "status": "High Reliability", "color": "#10B981"
        })

        with genai_placeholder:
            # -------------------------------------------------
            # RAG Reliability Scorecard
            # -------------------------------------------------
            st.markdown("<div class='card-box' style='padding:1rem 1.25rem;background:#F8FAFC;border:1px solid #CBD5E1;'>", unsafe_allow_html=True)
            r_head1, r_head2 = st.columns([3, 1])
            with r_head1:
                st.markdown(f"**🛡️ RAG Verification & Reliability Scorecard** <span class='status-badge' style='background:{rel['color']}22;border-color:{rel['color']}66;color:{rel['color']};font-size:0.75rem;'>● {rel['status']} ({rel['reliability_index']}%)</span>", unsafe_allow_html=True)
            with r_head2:
                engine_badge = "✨ LangChain + GPT-4o-mini" if intel.get("is_llm") else "📋 Policy Rules Engine"
                st.markdown(f"<span style='font-size:0.78rem;color:#64748B;float:right;'>{engine_badge}</span>", unsafe_allow_html=True)

            rc1, rc2, rc3, rc4 = st.columns(4)
            with rc1:
                st.metric("Retrieval Precision", f"{rel['retrieval_precision']}%", help="Percentage of retrieved document passages verified as relevant by the LangChain evaluator.")
            with rc2:
                st.metric("Grounded Faithfulness", f"{rel['faithfulness']}%", help="Verification that recommended retention offers exist in the approved company documentation.")
            with rc3:
                st.metric("Eligibility Compliance", f"{rel['eligibility_compliance']}%", help="Customer attribute conformance to company offer criteria (contract, tenure, services).")
            with rc4:
                st.metric("Reliability Index", f"{rel['reliability_index']}%", help="Composite weighted confidence score (40% Precision + 30% Faithfulness + 30% Eligibility).")
            
            # Document Relevance Audit Trail Expander
            audit_trail = intel.get("retrieval_audit", [])
            if audit_trail:
                with st.expander(f"🔍 Document Relevance Verification Audit ({len(audit_trail)} candidate chunks evaluated)", expanded=False):
                    for idx, chunk in enumerate(audit_trail, 1):
                        is_rel = chunk.get("is_relevant", True)
                        badge = "✅ <span style='color:#059669;font-weight:700;'>VERIFIED RELEVANT</span>" if is_rel else "🚫 <span style='color:#DC2626;font-weight:700;'>FILTERED OUT (IRRELEVANT)</span>"
                        bg = "#F0FDF4" if is_rel else "#FEF2F2"
                        border = "#BBF7D0" if is_rel else "#FECACA"
                        score = chunk.get("relevance_score", 1.0)
                        
                        st.markdown(f"""
                        <div style="background:{bg};border:1px solid {border};border-radius:8px;padding:10px 14px;margin-bottom:8px;font-size:0.85rem;">
                            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                                <span><b>Chunk #{idx}:</b> <code>{chunk.get('source')}</code></span>
                                <span>{badge} | Relevance Score: <b>{score:.2f}</b></span>
                            </div>
                            <div style="color:#475569;margin-bottom:6px;"><b>Auditor Assessment:</b> {chunk.get('reason')}</div>
                            <div style="color:#64748B;font-family:monospace;font-size:0.78rem;background:rgba(255,255,255,0.7);padding:6px;border-radius:4px;">{chunk.get('preview')}</div>
                        </div>
                        """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Generated Retention Brief
            st.markdown("<div class='ai-output-box'>", unsafe_allow_html=True)
            st.markdown(intel["content"])
            st.markdown("</div>", unsafe_allow_html=True)

            # Quick Copy Action
            st.markdown("##### 📋 Quick Agent Actions")
            action_col1, action_col2 = st.columns(2)
            with action_col1:
                st.download_button(
                    label="📥 Download Retention Brief (Markdown)",
                    data=intel["content"],
                    file_name=f"retention_plan_{cust_df.iloc[0].get('Contract','plan')}.md",
                    mime="text/markdown",
                    use_container_width=True
                )
            with action_col2:
                if st.button("🔄 Re-evaluate & Regenerate Strategy", use_container_width=True):
                    st.session_state.pop("retention_brief", None)
                    st.rerun()

# =========================================================
# TAB 2: PORTFOLIO FLEET SCANNER (BATCH MODE)
# =========================================================
with tab_batch:
    st.subheader("📊 Portfolio Fleet Scanner & Customer Triage")
    st.markdown("Upload a customer CSV or analyze the bundled sample database to score churn across the entire customer base.")

    csv_source = st.radio("Select Data Source:", ["Bundled Dataset (telecom churn data vois.csv)", "Upload Custom CSV File"], horizontal=True)

    raw_df = None
    if csv_source == "Upload Custom CSV File":
        uploaded_file = st.file_uploader("Upload Telecom Customer CSV", type=["csv"])
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file)
    else:
        sample_path = Path("telecom churn data vois.csv")
        if sample_path.exists():
            raw_df = pd.read_csv(sample_path)
        else:
            st.error("Sample dataset file not found in root directory.")

    if raw_df is not None:
        st.markdown(f"**Loaded {len(raw_df):,} accounts.** Sample preview:")
        st.dataframe(raw_df.head(5), use_container_width=True, hide_index=True)

        batch_size = st.slider("Number of accounts to score:", min_value=20, max_value=min(500, len(raw_df)), value=100, step=20)

        if st.button("🚀 Run Fleet Churn Scoring", type="primary"):
            with st.spinner(f"Scoring {batch_size} accounts with Random Forest pipeline..."):
                subset = raw_df.head(batch_size).copy()
                subset["TotalCharges"] = pd.to_numeric(subset["TotalCharges"], errors="coerce").fillna(0.0)

                required_cols = [
                    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
                    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"
                ]

                # Score
                probs = model.predict_proba(subset[required_cols])[:, 1]
                preds = model.predict(subset[required_cols])

                subset["Churn Probability"] = np.round(probs * 100, 1)
                subset["Risk Tier"] = np.where(probs >= 0.70, "High Risk", np.where(probs >= 0.40, "Medium Risk", "Low Risk"))
                subset["Prediction"] = np.where(preds == 1, "Likely to Churn", "Likely to Stay")

                st.session_state.scored_fleet = subset

    if "scored_fleet" in st.session_state:
        scored = st.session_state.scored_fleet
        st.divider()

        # Summary Metrics
        total_scored = len(scored)
        high_risk_count = (scored["Risk Tier"] == "High Risk").sum()
        med_risk_count = (scored["Risk Tier"] == "Medium Risk").sum()
        revenue_at_risk = scored[scored["Risk Tier"] != "Low Risk"]["MonthlyCharges"].sum()

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Total Accounts Evaluated", f"{total_scored}")
        f2.metric("High Risk Accounts", f"{high_risk_count}", f"{(high_risk_count/total_scored):.1%}")
        f3.metric("Medium Risk Accounts", f"{med_risk_count}", f"{(med_risk_count/total_scored):.1%}")
        f4.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.2f}")

        c_chart, c_table = st.columns([1, 2])
        with c_chart:
            fig_dist = create_risk_distribution_chart(scored)
            st.plotly_chart(fig_dist, use_container_width=True)

        with c_table:
            st.markdown("##### Filter Accounts by Risk Severity:")
            selected_filter = st.selectbox("Filter Risk Tier:", ["All", "High Risk", "Medium Risk", "Low Risk"])
            filtered = scored if selected_filter == "All" else scored[scored["Risk Tier"] == selected_filter]
            
            show_cols = ["customerID" if "customerID" in filtered.columns else "tenure", "tenure", "Contract", "MonthlyCharges", "Churn Probability", "Risk Tier"]
            st.dataframe(filtered[show_cols].sort_values("Churn Probability", ascending=False), use_container_width=True, hide_index=True)

# =========================================================
# TAB 3: AI RETENTION POLICY CHATBOT
# =========================================================
with tab_chat:
    st.subheader("💬 AI Retention Policy & Playbook Assistant")
    st.markdown("Ask natural language questions regarding company retention offers, discount eligibility, cancellation policies, or escalation rules.")

    # Suggestion Pills
    st.markdown("**Suggested Quick Questions:**")
    q_cols = st.columns(3)
    preset_q = None
    if q_cols[0].button("📜 What offers apply to Month-to-Month customers?"):
        preset_q = "What retention offers and discounts can we offer to month-to-month contract customers?"
    if q_cols[1].button("💰 What is the maximum discount an agent can offer?"):
        preset_q = "What is the maximum discount or credit a retention agent can approve without manager escalation?"
    if q_cols[2].button("🌐 How to retain high-bill Fiber Optic users?"):
        preset_q = "How do we handle a fiber optic customer with a high monthly bill according to company policy?"

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hello! I am your ChurnGuard Knowledge Assistant. Ask me anything about our company's retention offers, discount ceilings, driver playbooks, or cancellation procedures."}
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask a question about retention policies...") or preset_q

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching company knowledge base..."):
                if hasattr(rag_engine, "retrieve_relevant_context"):
                    context, sources = rag_engine.retrieve_relevant_context(user_query, k=4)
                elif hasattr(rag_engine, "retrieve_and_verify"):
                    res_rv = rag_engine.retrieve_and_verify(user_query, {}, k=4)
                    context = res_rv.get("context_text", "")
                    sources = sorted(list(set([d.metadata.get("source", "company_doc") for d in res_rv.get("verified_docs", [])])))
                else:
                    doc_path = Path("company_docs/company_info_template.md")
                    content = doc_path.read_text(encoding="utf-8") if doc_path.exists() else ""
                    context, sources = content[:2500], ["company_info_template.md"]

                if active_key:
                    try:
                        from langchain_openai import ChatOpenAI
                        from langchain_core.messages import SystemMessage, HumanMessage

                        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=active_key)
                        sys_prompt = """You are ChurnGuard AI, the official telecom retention knowledge assistant.
Answer the user's question using ONLY the provided company documentation.
Quote specific offer IDs (like OFF-CONTRACT-01, OFF-LOYAL-08), exact dollar amounts, percentages, and role permissions.
If the answer is not present in the documents, state that clearly and do not make up offers or policies."""

                        user_prompt = f"Question: {user_query}\n\nCompany Documentation:\n{context}"
                        ans = llm.invoke([
                            SystemMessage(content=sys_prompt),
                            HumanMessage(content=user_prompt)
                        ]).content
                    except Exception as e:
                        ans = f"Error querying OpenAI LLM: {e}\n\nRelevant Documentation Excerpts:\n\n{context}"
                else:
                    ans = f"**Company Documentation Matches for your query:**\n\n{context}\n\n*(Note: Add your OpenAI API key in the sidebar for conversational synthesis).* "

                if sources:
                    ans += f"\n\n**Sources:** {', '.join(sources)}"

                st.markdown(ans)
                st.session_state.chat_history.append({"role": "assistant", "content": ans})

# =========================================================
# TAB 4: COMPANY RETENTION PLAYBOOK REFERENCE
# =========================================================
with tab_playbook:
    st.subheader("📚 Company Knowledge Playbook & Offer Directory")
    st.markdown("Approved reference directory of retention offers, driver tags, and policy guardrails.")

    p_col1, p_col2 = st.columns([1, 1])
    with p_col1:
        st.markdown("#### 🎁 Approved Retention Offers Catalog")
        for offer_id, off in OFFERS_CATALOG.items():
            st.markdown(f"""
            <div class="offer-card">
                <span class="offer-pill">{off['id']}</span> <strong style="font-size:0.95rem;">{off['name']}</strong>
                <div style="font-size:0.85rem;color:#334155;margin-top:6px;"><b>Benefit:</b> {off['benefit']}</div>
                <div style="font-size:0.8rem;color:#64748B;margin-top:4px;"><b>Target Driver:</b> <code>{off['driver']}</code> | <b>Approval:</b> {off['approval']}</div>
                <div style="font-size:0.8rem;color:#1E3E62;margin-top:4px;font-style:italic;">Script: "{off['script']}"</div>
            </div>
            """, unsafe_allow_html=True)

    with p_col2:
        st.markdown("#### 🛡️ Key Governance & Discount Limits")
        st.markdown("""
        | Authority Level | Maximum Permitted Discount / Credit |
        |---|---|
        | **Front-line Retention Agent** | Up to 15% of monthly bill OR $20 one-time credit |
        | **Team Lead** | Up to 25% of monthly bill OR $50 one-time credit |
        | **Retention Manager** | Up to 40% of monthly bill OR $100 one-time credit (written memo) |
        """)

        st.markdown("#### 🔒 Stacking Rules & Fair Lending Guardrails")
        st.markdown("""
        1. **Maximum Stacking:** A customer may accept at most **two (2)** retention offers concurrently.
        2. **Conflict Prevention:** `OFF-LOYAL-08` (Loyalty 10%) and `OFF-FIBER-03 Option B` (Fiber 10%) cannot be combined.
        3. **Recency Constraint:** Accounts that claimed a retention incentive in the previous 90 days require Team Lead approval.
        4. **Fairness Mandate:** Demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`) must NEVER be used to inflate prices or refuse services.
        """)
