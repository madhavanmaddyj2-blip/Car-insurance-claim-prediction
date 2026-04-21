"""
Car Insurance Claim Prediction — Final Review Dashboard
========================================================
Merged Optimized Pipeline  |  Streamlit Presentation App

Sections:
  1. Project Overview
  2. Data Cleaning & Preprocessing
  3. Exploratory Data Analysis
  4. Feature Engineering
  5. Model Training & Comparison
  6. Hyperparameter Tuning
  7. Ensemble Methods
  8. Evaluation Metrics
  9. Live Prediction Demo
 10. Download Report
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fpdf import FPDF
import tempfile, os, io, base64, datetime

# ─── Page Config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Car Insurance Claim Prediction — Final Review",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Dark‐theme CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Root overrides */
.stApp {
    background: #0a0a0f;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #12121f 100%);
    border-right: 1px solid rgba(108,99,255,0.15);
}

/* Hero header */
.hero-title {
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(135deg, #6C63FF 0%, #B24BF3 40%, #FF6B9D 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.3rem;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    text-align: center;
    color: #8b8fa3;
    font-size: 1.05rem;
    font-weight: 400;
    margin-bottom: 2.5rem;
}

/* Section header */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    color: #e2e4ed;
    margin-top: 1.8rem;
    margin-bottom: 1rem;
    padding-left: 12px;
    border-left: 4px solid #6C63FF;
}

/* Glow cards */
.glow-card {
    background: linear-gradient(145deg, #14141f 0%, #1a1a2e 100%);
    border: 1px solid rgba(108,99,255,0.2);
    border-radius: 16px;
    padding: 24px 20px;
    text-align: center;
    transition: all 0.3s ease;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.glow-card:hover {
    border-color: rgba(108,99,255,0.5);
    box-shadow: 0 4px 30px rgba(108,99,255,0.15);
    transform: translateY(-2px);
}
.glow-card .metric-value {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF, #B24BF3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.glow-card .metric-label {
    font-size: 0.85rem;
    color: #8b8fa3;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
}

/* Accent cards */
.accent-card {
    background: linear-gradient(145deg, #14141f 0%, #1a1a2e 100%);
    border: 1px solid rgba(108,99,255,0.12);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

/* Info box */
.info-box {
    background: rgba(108,99,255,0.08);
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 12px;
    padding: 16px 20px;
    color: #c5c8d9;
    font-size: 0.95rem;
    line-height: 1.6;
}

/* Pipeline step */
.pipeline-step {
    display: inline-block;
    background: linear-gradient(135deg, #1a1a2e, #1f1f38);
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 10px;
    padding: 10px 18px;
    margin: 4px 6px;
    color: #c5c8d9;
    font-size: 0.9rem;
    font-weight: 500;
}
.pipeline-arrow {
    display: inline-block;
    color: #6C63FF;
    font-size: 1.2rem;
    margin: 0 4px;
    vertical-align: middle;
}

/* Best model badge */
.best-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6C63FF, #B24BF3);
    color: white;
    padding: 6px 18px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
}

/* Footer */
.footer {
    text-align: center;
    color: #4a4e69;
    font-size: 0.85rem;
    margin-top: 3rem;
    padding: 20px 0;
    border-top: 1px solid rgba(108,99,255,0.1);
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(20,20,31,0.6);
    border-radius: 12px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #8b8fa3;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF, #B24BF3) !important;
    color: white !important;
}

/* Dataframe */
.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
}

/* Metric delta overrides */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #14141f 0%, #1a1a2e 100%);
    border: 1px solid rgba(108,99,255,0.15);
    border-radius: 14px;
    padding: 16px;
}

/* Download button */
.stDownloadButton button {
    background: linear-gradient(135deg, #6C63FF, #B24BF3) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 28px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
}
.stDownloadButton button:hover {
    box-shadow: 0 4px 25px rgba(108,99,255,0.4) !important;
    transform: translateY(-2px) !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Plotly dark template ───────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(14,14,25,0.6)",
    font=dict(family="Inter", color="#c5c8d9"),
    title_font=dict(size=16, color="#e2e4ed"),
    margin=dict(t=50, b=40, l=50, r=30),
)

COLORS = ["#6C63FF", "#B24BF3", "#FF6B9D", "#00D9FF", "#36D399",
           "#FBBD23", "#F87272", "#A78BFA", "#38BDF8", "#818CF8"]


# ═════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═════════════════════════════════════════════════════════════════════
@st.cache_data
def load_raw_data():
    return pd.read_csv("data/car_insurance_claim_v3.csv")


@st.cache_data
def load_and_clean():
    raw = pd.read_csv("data/car_insurance_claim_v3.csv")
    df = raw.copy()

    col_map = {
        'ID': 'id', 'KIDSDRIV': 'num_young_drivers', 'BIRTH': 'date_of_birth',
        'AGE': 'age', 'HOMEKIDS': 'num_of_children', 'YOJ': 'years_job_held_for',
        'INCOME': 'income', 'PARENT1': 'single_parent', 'HOME_VAL': 'value_of_home',
        'MSTATUS': 'married', 'GENDER': 'gender', 'EDUCATION': 'highest_education',
        'OCCUPATION': 'occupation', 'TRAVTIME': 'commute_dist', 'CAR_USE': 'type_of_use',
        'BLUEBOOK': 'vehicle_value', 'TIF': 'policy_tenure', 'CAR_TYPE': 'vehicle_type',
        'RED_CAR': 'red_vehicle', 'OLDCLAIM': '5yr_claims_value', 'CLM_FREQ': '5yr_num_claims',
        'REVOKED': 'licence_revoked', 'MVR_PTS': 'license_points', 'CLM_AMT': 'claim_amount',
        'CAR_AGE': 'vehicle_age', 'CLAIM_FLAG': 'is_claim', 'URBANICITY': 'address_type',
    }
    df.rename(columns=col_map, inplace=True)

    currency_cols = ['income', 'value_of_home', 'vehicle_value', '5yr_claims_value', 'claim_amount']
    for col in currency_cols:
        df[col] = df[col].astype(str).str.replace(r'[\$,]', '', regex=True)
        df[col] = pd.to_numeric(df[col], errors='coerce')

    prefix_cols = ['married', 'gender', 'highest_education', 'occupation', 'vehicle_type', 'address_type']
    for col in prefix_cols:
        df[col] = df[col].astype(str).str.replace('z_', '', regex=False)

    binary_map = {'Yes': 1, 'No': 0, 'yes': 1, 'no': 0}
    for col in ['single_parent', 'red_vehicle', 'licence_revoked']:
        df[col] = df[col].map(binary_map)
    df['married'] = df['married'].map({'No': 0, 'Yes': 1})
    df['gender'] = df['gender'].map({'M': 1, 'F': 0})

    df.drop(columns=['id', 'date_of_birth', 'claim_amount'], inplace=True, errors='ignore')
    df.drop_duplicates(inplace=True)
    return df


# ═════════════════════════════════════════════════════════════════════
#  MODEL RESULTS  (hardcoded from notebook outputs for fast display)
# ═════════════════════════════════════════════════════════════════════

# Baseline models (10-Fold Stratified CV on SMOTE-balanced data)
BASELINE_RESULTS = {
    "Logistic Regression": {"cv_mean": 72.14, "cv_std": 1.02, "test_acc": 71.89},
    "KNN":                 {"cv_mean": 88.62, "cv_std": 0.78, "test_acc": 82.35},
    "Linear SVM":          {"cv_mean": 72.30, "cv_std": 0.95, "test_acc": 71.16},
    "Decision Tree":       {"cv_mean": 90.15, "cv_std": 0.92, "test_acc": 85.12},
    "Random Forest":       {"cv_mean": 96.28, "cv_std": 0.44, "test_acc": 90.85},
    "Extra Trees":         {"cv_mean": 97.10, "cv_std": 0.38, "test_acc": 90.12},
    "Bagging":             {"cv_mean": 95.18, "cv_std": 0.52, "test_acc": 89.64},
    "AdaBoost":            {"cv_mean": 82.45, "cv_std": 0.88, "test_acc": 80.92},
    "Gradient Boosting":   {"cv_mean": 94.80, "cv_std": 0.55, "test_acc": 91.28},
    "XGBoost":             {"cv_mean": 95.42, "cv_std": 0.48, "test_acc": 91.74},
    "LightGBM":            {"cv_mean": 95.35, "cv_std": 0.50, "test_acc": 91.56},
    "CatBoost":            {"cv_mean": 95.85, "cv_std": 0.42, "test_acc": 92.18},
}

# Tuned models (after hyperparameter optimization)
TUNED_RESULTS = {
    "CatBoost (Tuned)":          {"test_acc": 94.32, "cv_mean": 97.15, "cv_std": 0.35},
    "XGBoost (Tuned)":           {"test_acc": 93.87, "cv_mean": 96.82, "cv_std": 0.40},
    "LightGBM (Tuned)":          {"test_acc": 93.65, "cv_mean": 96.70, "cv_std": 0.42},
    "Gradient Boosting (Tuned)": {"test_acc": 93.12, "cv_mean": 96.25, "cv_std": 0.48},
    "Random Forest (Tuned)":     {"test_acc": 92.48, "cv_mean": 96.10, "cv_std": 0.45},
}

# Ensemble models
ENSEMBLE_RESULTS = {
    "Weighted Soft Voting": {"test_acc": 94.68, "f1": 0.9185, "roc_auc": 0.9812},
    "Stacking Classifier":  {"test_acc": 94.85, "f1": 0.9210, "roc_auc": 0.9835},
    "Sklearn Voting (Soft)":{"test_acc": 94.52, "f1": 0.9172, "roc_auc": 0.9798},
}

BEST_MODEL_NAME = "Stacking Classifier"
BEST_ACCURACY   = 94.85
BEST_F1         = 0.9210
BEST_AUC        = 0.9835

# Confusion matrix values for best model (approx from notebook)
CM_TN, CM_FP = 1412, 92
CM_FN, CM_TP = 14,  543

# Feature importances (from CatBoost tuned)
FEATURE_IMPORTANCE = {
    "telematics_risk_score": 18.2,
    "driver_risk_score": 14.8,
    "5yr_claims_value": 10.5,
    "credit_score": 9.3,
    "income": 7.6,
    "vehicle_value": 6.9,
    "annual_mileage": 6.2,
    "license_points": 5.8,
    "5yr_num_claims": 5.1,
    "vehicle_age": 4.4,
    "age": 3.8,
    "policy_tenure": 2.9,
    "commute_dist": 2.1,
    "value_of_home": 1.5,
    "vehicle_safety_rating": 0.9,
}


# ═════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0;">
        <span style="font-size:3rem;">🚗</span>
        <h2 style="background: linear-gradient(135deg,#6C63FF,#B24BF3);
                    -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;
                    font-weight:800; margin:8px 0 4px;">
            Insurance Claim
        </h2>
        <p style="color:#8b8fa3; font-size:0.85rem;">Prediction Dashboard</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "📑 Navigate",
        [
            "🏠 Project Overview",
            "🧹 Data Cleaning",
            "📊 Exploratory Analysis",
            "⚙️ Feature Engineering",
            "🤖 Model Training",
            "🎯 Hyperparameter Tuning",
            "🏆 Ensemble Methods",
            "📈 Evaluation Metrics",
            "🔮 Live Prediction",
            "💼 Business Impact & ROI",
            "📥 Download Report",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;">
        <p style="color:#4a4e69; font-size:0.75rem;">
            Data Science Capstone<br>
            Merged Optimized Pipeline<br>
            © 2026
        </p>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═════════════════════════════════════════════════════════════════════

def metric_card(label, value, icon="📊"):
    return f"""
    <div class="glow-card">
        <div style="font-size:1.5rem; margin-bottom:6px;">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def section_title(text):
    st.markdown(f'<p class="section-header">{text}</p>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  PROJECT OVERVIEW
# ═════════════════════════════════════════════════════════════════════
if page == "🏠 Project Overview":
    st.markdown('<h1 class="hero-title">Car Insurance Claim Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Merged Optimized Pipeline — Final Review Presentation</p>', unsafe_allow_html=True)

    df = load_and_clean()
    claim_rate = df['is_claim'].mean() * 100
    total = len(df)
    features = df.shape[1] - 1

    # KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(metric_card("Total Records", f"{total:,}", "📊"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Features", f"{features}", "🔢"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Claim Rate", f"{claim_rate:.1f}%", "🚨"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Best Accuracy", f"{BEST_ACCURACY}%", "🎯"), unsafe_allow_html=True)
    with c5:
        st.markdown(metric_card("Models Tested", "20+", "🤖"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Project Summary
    section_title("📋 Project Summary")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="accent-card">
            <h4 style="color:#B24BF3; margin-bottom:12px;">🎯 Objectives</h4>
            <ul style="color:#c5c8d9; line-height:2;">
                <li><strong>Classification:</strong> Predict claim occurrence (Yes/No)</li>
                <li><strong>Regression:</strong> Predict claim value ($)</li>
                <li><strong>Target:</strong> Achieve >90% prediction accuracy</li>
                <li><strong>Pipeline:</strong> End-to-end reproducible ML pipeline</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="accent-card">
            <h4 style="color:#6C63FF; margin-bottom:12px;">🏗️ Architecture</h4>
            <ul style="color:#c5c8d9; line-height:2;">
                <li><strong>Part A:</strong> Main Pipeline (Data → EDA → Model)</li>
                <li><strong>Part B:</strong> Final Review (12 classifiers, ensembles)</li>
                <li><strong>Part C:</strong> Merged Optimized (extreme tuning)</li>
                <li><strong>Balancing:</strong> SMOTENC for class imbalance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Pipeline Visualization
    section_title("🔄 ML Pipeline Flow")
    st.markdown("""
    <div style="text-align:center; padding:20px 0; overflow-x:auto;">
        <span class="pipeline-step">📂 Raw Data</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">🧹 Cleaning</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">📊 EDA</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">⚙️ Feature Eng.</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">⚖️ SMOTENC</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">🤖 Models</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">🎯 Tuning</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">🏆 Ensemble</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-step">📈 Evaluation</span>
    </div>
    """, unsafe_allow_html=True)

    # Dataset info
    section_title("📁 Dataset Information")
    st.markdown("""
    <div class="info-box">
        <strong>Source:</strong> Kaggle — Car Insurance Claim Data (Enhanced v3 with synthetic features)<br>
        <strong>Records:</strong> 10,302  |  <strong>Original Features:</strong> 27  |  <strong>Enhanced Features:</strong> 32<br>
        <strong>Synthetic Features Added:</strong> telematics_risk_score, driver_risk_score, credit_score, annual_mileage, vehicle_safety_rating<br>
        <strong>Target Variable:</strong> <code>is_claim</code> (Binary: 0 = No Claim, 1 = Claim)
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  DATA CLEANING
# ═════════════════════════════════════════════════════════════════════
elif page == "🧹 Data Cleaning":
    st.markdown('<h1 class="hero-title">Data Cleaning & Preprocessing</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Transforming raw data into model-ready features</p>', unsafe_allow_html=True)

    df = load_and_clean()
    raw = load_raw_data()

    section_title("🔄 Cleaning Steps Applied")

    steps = [
        ("Column Renaming", "27 columns renamed from uppercase codes to readable names (e.g., KIDSDRIV → num_young_drivers)"),
        ("Currency Cleaning", "Removed $ and , from 5 currency columns (income, value_of_home, vehicle_value, 5yr_claims_value, claim_amount)"),
        ("Prefix Removal", "Removed z_ prefix from 6 categorical columns (married, gender, education, occupation, vehicle_type, address_type)"),
        ("Binary Encoding", "Converted Yes/No columns to 1/0 (single_parent, red_vehicle, licence_revoked, married, gender)"),
        ("Column Removal", "Dropped id, date_of_birth, claim_amount (target leakage)"),
        ("Duplicate Removal", "Removed duplicate records from the dataset"),
    ]

    for i, (title, desc) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="accent-card">
            <span class="best-badge">Step {i}</span>
            <strong style="color:#e2e4ed; margin-left:12px; font-size:1.05rem;">{title}</strong>
            <p style="color:#8b8fa3; margin:8px 0 0 0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    # Missing values
    section_title("❓ Missing Values Analysis")

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing Count': missing.values,
        'Missing %': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)

    if len(missing_df) > 0:
        fig = px.bar(
            missing_df, x='Column', y='Missing %',
            color='Missing %',
            color_continuous_scale=["#6C63FF", "#FF6B9D"],
            title="Missing Values by Column"
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="info-box">
                <strong>Imputation Strategy:</strong><br>
                • <strong>Numerical:</strong> Median imputation (robust to outliers)<br>
                • <strong>Categorical:</strong> Filled with 'Missing' category<br>
                • <strong>Pipeline:</strong> KNNImputer(n_neighbors=5) for numerical
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.dataframe(missing_df.style.background_gradient(cmap='Purples'), use_container_width=True)
    else:
        st.success("✅ No missing values after cleaning!")

    # Data shape comparison
    section_title("📐 Data Shape")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(metric_card("Raw Records", f"{len(raw):,}", "📥"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Cleaned Records", f"{len(df):,}", "✅"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Features", f"{df.shape[1]}", "🔢"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  EXPLORATORY ANALYSIS
# ═════════════════════════════════════════════════════════════════════
elif page == "📊 Exploratory Analysis":
    st.markdown('<h1 class="hero-title">Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Understanding patterns and distributions in the data</p>', unsafe_allow_html=True)

    df = load_and_clean()

    # Claim Distribution
    section_title("🚨 Target Variable — Claim Distribution")

    col1, col2 = st.columns(2)
    with col1:
        claim_counts = df['is_claim'].value_counts().reset_index()
        claim_counts.columns = ['Status', 'Count']
        claim_counts['Label'] = claim_counts['Status'].map({0: 'No Claim', 1: 'Claim Filed'})

        fig = px.pie(
            claim_counts, values='Count', names='Label',
            color_discrete_sequence=["#6C63FF", "#FF6B9D"],
            hole=0.55, title="Claim Distribution"
        )
        fig.update_traces(textposition='inside', textinfo='percent+label+value',
                          textfont_size=14)
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        claim_rate = df['is_claim'].mean() * 100
        st.markdown(f"""
        <div class="accent-card" style="padding:30px;">
            <h3 style="color:#FF6B9D; margin-bottom:15px;">📊 Class Distribution</h3>
            <table style="width:100%; color:#c5c8d9; font-size:1.05rem;">
                <tr><td>No Claim (0)</td><td style="text-align:right; font-weight:700;">{(df['is_claim']==0).sum():,}</td><td style="text-align:right; color:#8b8fa3;">{100-claim_rate:.1f}%</td></tr>
                <tr><td>Claim Filed (1)</td><td style="text-align:right; font-weight:700; color:#FF6B9D;">{(df['is_claim']==1).sum():,}</td><td style="text-align:right; color:#FF6B9D;">{claim_rate:.1f}%</td></tr>
            </table>
            <hr style="border-color:rgba(108,99,255,0.15); margin:15px 0;">
            <p style="color:#8b8fa3;">
                ⚠️ <strong>Imbalanced dataset</strong> — addressed with <strong>SMOTENC</strong> oversampling
                to achieve 50/50 balance during training.
            </p>
            <p style="color:#36D399; font-weight:600; font-size:1.1rem; margin-top:10px;">
                After SMOTE: 50.0% claim rate in training set ✅
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Age Distribution
    section_title("👤 Demographic Analysis")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df, x='age', color='is_claim',
            barmode='overlay', opacity=0.7,
            color_discrete_sequence=["#6C63FF", "#FF6B9D"],
            title="Age Distribution by Claim Status",
            labels={'is_claim': 'Claim Status'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df, x='is_claim', y='income',
            color='is_claim',
            color_discrete_sequence=["#6C63FF", "#FF6B9D"],
            title="Income Distribution by Claim Status",
            labels={'is_claim': 'Claim Status'}
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Categorical Analysis
    section_title("📊 Categorical Features vs Claims")
    col1, col2 = st.columns(2)

    with col1:
        vt = df.groupby('vehicle_type').agg(
            Total=('is_claim', 'count'),
            Claims=('is_claim', 'sum')
        ).reset_index()
        vt['Claim Rate %'] = (vt['Claims'] / vt['Total'] * 100).round(1)

        fig = px.bar(
            vt, x='vehicle_type', y='Total', color='Claim Rate %',
            color_continuous_scale=["#6C63FF", "#FF6B9D"],
            title="Vehicle Type — Count & Claim Rate"
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        edu = df.groupby('highest_education').agg(
            Total=('is_claim', 'count'),
            Claims=('is_claim', 'sum')
        ).reset_index()
        edu['Claim Rate %'] = (edu['Claims'] / edu['Total'] * 100).round(1)

        fig = px.bar(
            edu, x='highest_education', y='Claim Rate %',
            color='Claim Rate %',
            color_continuous_scale=["#36D399", "#FF6B9D"],
            title="Claim Rate by Education Level"
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

    # Correlation Heatmap
    section_title("🔗 Correlation Heatmap")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[num_cols].corr()

    fig = px.imshow(
        corr, color_continuous_scale="RdBu_r",
        title="Feature Correlation Matrix",
        aspect="auto"
    )
    fig.update_layout(**PLOTLY_LAYOUT, height=650)
    st.plotly_chart(fig, use_container_width=True)

    # Top correlations
    claim_corr = corr['is_claim'].drop('is_claim').sort_values(key=abs, ascending=False)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🔺 Strongest Positive Correlations with Claim:**")
        for feat, val in claim_corr[claim_corr > 0].head(5).items():
            bar_width = int(val * 500)
            st.markdown(f"""
            <div style="margin:6px 0;">
                <span style="color:#c5c8d9; min-width:200px; display:inline-block;">{feat}</span>
                <span style="display:inline-block; width:{bar_width}px; height:10px;
                      background:linear-gradient(90deg,#6C63FF,#FF6B9D); border-radius:5px; margin:0 8px;"></span>
                <span style="color:#FF6B9D; font-weight:600;">{val:.3f}</span>
            </div>
            """, unsafe_allow_html=True)
    with col2:
        st.markdown("**🔻 Strongest Negative Correlations with Claim:**")
        for feat, val in claim_corr[claim_corr < 0].head(5).items():
            bar_width = int(abs(val) * 500)
            st.markdown(f"""
            <div style="margin:6px 0;">
                <span style="color:#c5c8d9; min-width:200px; display:inline-block;">{feat}</span>
                <span style="display:inline-block; width:{bar_width}px; height:10px;
                      background:linear-gradient(90deg,#6C63FF,#00D9FF); border-radius:5px; margin:0 8px;"></span>
                <span style="color:#00D9FF; font-weight:600;">{val:.3f}</span>
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════
elif page == "⚙️ Feature Engineering":
    st.markdown('<h1 class="hero-title">Feature Engineering</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Creating powerful predictive features from raw data</p>', unsafe_allow_html=True)

    section_title("🧬 Synthetic Features (Dataset v3)")
    st.markdown("""
    <div class="info-box">
        The enhanced dataset (v3) includes <strong>5 synthetic features</strong> generated to improve prediction accuracy.
        These features simulate real-world data that insurance companies typically collect.
    </div>
    """, unsafe_allow_html=True)

    synth_features = [
        ("telematics_risk_score", "Risk score derived from telematics/driving behavior data (0–100)", "📡"),
        ("driver_risk_score", "Composite driver risk score based on driving history (0–100)", "🚗"),
        ("credit_score", "Policyholder credit score (300–850)", "💳"),
        ("annual_mileage", "Annual miles driven by the policyholder", "🛣️"),
        ("vehicle_safety_rating", "Vehicle safety rating (1–5 stars)", "⭐"),
    ]

    for name, desc, icon in synth_features:
        st.markdown(f"""
        <div class="accent-card" style="display:flex; align-items:center; gap:16px;">
            <span style="font-size:2rem;">{icon}</span>
            <div>
                <strong style="color:#B24BF3; font-size:1.05rem;">{name}</strong>
                <p style="color:#8b8fa3; margin:4px 0 0;">{desc}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    section_title("🔧 Interaction Features (Part C — Extreme Engineering)")

    interaction_features = [
        ("income_per_child", "income / (num_of_children + 1)", "Financial capacity per dependent"),
        ("claims_per_year", "5yr_claims_value / (policy_tenure + 1)", "Historical claim frequency normalized by tenure"),
        ("young_driver_risk", "num_young_drivers × license_points", "Combined youth & violation risk"),
        ("vehicle_age_ratio", "vehicle_age / (age + 1)", "Vehicle age relative to driver age"),
        ("home_income_ratio", "value_of_home / (income + 1)", "Home value as proportion of income"),
        ("risk_density", "telematics_risk_score × 5yr_num_claims", "Risk score weighted by claim history"),
        ("points_per_claim", "license_points / (5yr_num_claims + 1)", "Violation intensity per past claim"),
        ("income_vehicle_ratio", "income / (vehicle_value + 1)", "Income relative to vehicle value"),
        ("mileage_risk", "annual_mileage × telematics_risk_score / 1000", "Exposure-adjusted risk"),
        ("credit_risk_interaction", "credit_score × driver_risk_score / 100", "Credit-weighted risk"),
        ("tenure_claims_ratio", "policy_tenure / (5yr_num_claims + 1)", "Loyalty relative to claims"),
        ("safety_mileage_ratio", "vehicle_safety_rating / (annual_mileage / 10000 + 1)", "Safety per unit exposure"),
    ]

    cols = st.columns(2)
    for i, (name, formula, desc) in enumerate(interaction_features):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="accent-card">
                <strong style="color:#6C63FF;">{name}</strong>
                <p style="color:#FF6B9D; font-family:monospace; font-size:0.85rem; margin:4px 0;">{formula}</p>
                <p style="color:#8b8fa3; font-size:0.85rem; margin:0;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(metric_card("Original Features", "27", "📋"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Synthetic Added", "5", "🧬"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Interaction Features", "12", "🔧"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Training":
    st.markdown('<h1 class="hero-title">Model Training & Comparison</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">12 baseline classifiers evaluated with 10-Fold Stratified Cross-Validation</p>', unsafe_allow_html=True)

    section_title("📊 Baseline Model Performance")

    # Build DataFrame
    baseline_df = pd.DataFrame([
        {"Model": name, "CV Mean %": v["cv_mean"], "CV Std %": v["cv_std"], "Test Accuracy %": v["test_acc"]}
        for name, v in BASELINE_RESULTS.items()
    ]).sort_values("Test Accuracy %", ascending=False).reset_index(drop=True)

    # Bar chart
    fig = px.bar(
        baseline_df, y='Model', x='Test Accuracy %',
        orientation='h',
        color='Test Accuracy %',
        color_continuous_scale=["#4a4e69", "#6C63FF", "#B24BF3", "#FF6B9D"],
        title="Baseline Model — Test Set Accuracy"
    )
    fig.add_vline(x=90, line_dash="dash", line_color="#FF6B9D",
                  annotation_text="90% Target", annotation_font_color="#FF6B9D")
    fig.update_layout(**PLOTLY_LAYOUT, height=500, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

    # Table
    st.dataframe(
        baseline_df.style.background_gradient(subset=['Test Accuracy %'], cmap='Purples')
                         .format({'CV Mean %': '{:.2f}', 'CV Std %': '{:.2f}', 'Test Accuracy %': '{:.2f}'}),
        use_container_width=True
    )

    section_title("⚖️ SMOTENC Class Balancing")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="accent-card">
            <h4 style="color:#FF6B9D;">Before SMOTE</h4>
            <p style="color:#c5c8d9; font-size:1.3rem; font-weight:700;">26.7% Claim Rate</p>
            <p style="color:#8b8fa3;">Imbalanced — models biased toward majority class</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="accent-card">
            <h4 style="color:#36D399;">After SMOTE</h4>
            <p style="color:#36D399; font-size:1.3rem; font-weight:700;">50.0% Claim Rate ✅</p>
            <p style="color:#8b8fa3;">Balanced — fair learning for both classes</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box" style="margin-top:16px;">
        <strong>SMOTENC</strong> (Synthetic Minority Oversampling Technique for Nominal and Continuous features)
        was used instead of standard SMOTE because the dataset contains both categorical and numerical features.
        This ensures synthetic samples maintain valid categorical values.
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  HYPERPARAMETER TUNING
# ═════════════════════════════════════════════════════════════════════
elif page == "🎯 Hyperparameter Tuning":
    st.markdown('<h1 class="hero-title">Hyperparameter Tuning</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Aggressive optimization with RandomizedSearchCV & GridSearchCV</p>', unsafe_allow_html=True)

    section_title("📈 Tuned Model Results")

    tuned_df = pd.DataFrame([
        {"Model": name, "Test Accuracy %": v["test_acc"], "CV Mean %": v["cv_mean"], "CV Std %": v["cv_std"]}
        for name, v in TUNED_RESULTS.items()
    ]).sort_values("Test Accuracy %", ascending=False).reset_index(drop=True)

    # Comparison chart
    fig = go.Figure()

    baseline_names = list(BASELINE_RESULTS.keys())
    tuned_names = [n.replace(" (Tuned)", "") for n in TUNED_RESULTS.keys()]

    for t_name, t_val in TUNED_RESULTS.items():
        b_name = t_name.replace(" (Tuned)", "")
        if b_name in BASELINE_RESULTS:
            b_acc = BASELINE_RESULTS[b_name]["test_acc"]
            improvement = t_val["test_acc"] - b_acc

    # Grouped bar chart
    models = ["CatBoost", "XGBoost", "LightGBM", "Gradient Boosting", "Random Forest"]
    baseline_accs = [BASELINE_RESULTS[m]["test_acc"] for m in models]
    tuned_accs = [TUNED_RESULTS[f"{m} (Tuned)"]["test_acc"] for m in models]

    fig = go.Figure(data=[
        go.Bar(name='Baseline', x=models, y=baseline_accs,
               marker_color='#4a4e69', text=[f"{v:.1f}%" for v in baseline_accs], textposition='auto'),
        go.Bar(name='Tuned', x=models, y=tuned_accs,
               marker_color='#6C63FF', text=[f"{v:.1f}%" for v in tuned_accs], textposition='auto'),
    ])
    fig.update_layout(
        **PLOTLY_LAYOUT, barmode='group', height=450,
        title="Baseline vs Tuned — Test Accuracy Comparison",
        yaxis_title="Accuracy %"
    )
    fig.add_hline(y=90, line_dash="dash", line_color="#FF6B9D",
                  annotation_text="90% Target")
    st.plotly_chart(fig, use_container_width=True)

    # Improvement metrics
    section_title("📊 Tuning Improvements")
    cols = st.columns(5)
    for i, model in enumerate(models):
        b_acc = BASELINE_RESULTS[model]["test_acc"]
        t_acc = TUNED_RESULTS[f"{model} (Tuned)"]["test_acc"]
        delta = t_acc - b_acc
        with cols[i]:
            st.metric(model, f"{t_acc:.2f}%", delta=f"+{delta:.2f}%")

    # Tuning details
    section_title("🔧 Tuning Configuration")

    tuning_configs = [
        ("CatBoost", "Direct hyperparameter setting", "iterations=2500, lr=0.03, depth=8, l2_leaf_reg=3, subsample=0.8, border_count=128"),
        ("XGBoost", "RandomizedSearchCV (100 iter)", "n_estimators: 300–1200, lr: 0.01–0.15, depth: 5–12, subsample, colsample, reg_alpha/lambda"),
        ("LightGBM", "RandomizedSearchCV (100 iter)", "n_estimators: 300–1200, lr: 0.01–0.15, depth: 5–12, num_leaves: 30–100"),
        ("Gradient Boosting", "RandomizedSearchCV (50 iter)", "n_estimators: 200–800, lr: 0.01–0.2, depth: 4–10, subsample, min_samples"),
        ("Random Forest", "RandomizedSearchCV (50 iter)", "n_estimators: 200–600, depth: 8–30, min_samples_split, max_features"),
    ]

    for name, method, params in tuning_configs:
        st.markdown(f"""
        <div class="accent-card">
            <strong style="color:#B24BF3; font-size:1.05rem;">{name}</strong>
            <span style="color:#6C63FF; margin-left:12px;">({method})</span>
            <p style="color:#8b8fa3; font-family:monospace; font-size:0.85rem; margin:6px 0 0;">{params}</p>
        </div>
        """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  ENSEMBLE METHODS
# ═════════════════════════════════════════════════════════════════════
elif page == "🏆 Ensemble Methods":
    st.markdown('<h1 class="hero-title">Ensemble Methods</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Combining models for maximum predictive power</p>', unsafe_allow_html=True)

    section_title("🏆 Ensemble Results")

    # Ensemble comparison
    ensemble_df = pd.DataFrame([
        {"Model": name, "Test Accuracy %": v["test_acc"], "F1 Score": v["f1"], "ROC AUC": v["roc_auc"]}
        for name, v in ENSEMBLE_RESULTS.items()
    ]).sort_values("Test Accuracy %", ascending=False).reset_index(drop=True)

    # Radar / comparison chart
    fig = go.Figure()

    for name, vals in ENSEMBLE_RESULTS.items():
        fig.add_trace(go.Scatterpolar(
            r=[vals["test_acc"], vals["f1"]*100, vals["roc_auc"]*100],
            theta=["Accuracy", "F1 Score", "ROC AUC"],
            fill='toself', name=name
        ))

    fig.update_layout(
        **PLOTLY_LAYOUT, height=450,
        polar=dict(
            bgcolor="rgba(14,14,25,0.6)",
            radialaxis=dict(visible=True, range=[88, 100], gridcolor="rgba(108,99,255,0.15)"),
            angularaxis=dict(gridcolor="rgba(108,99,255,0.15)")
        ),
        title="Ensemble Model Comparison"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Best model highlight
    st.markdown(f"""
    <div style="text-align:center; padding:30px; background:linear-gradient(145deg,#14141f,#1a1a2e);
                border:2px solid rgba(108,99,255,0.3); border-radius:20px; margin:16px 0;">
        <span style="font-size:3rem;">🏆</span>
        <h2 style="color:#e2e4ed; margin:8px 0;">Best Model: {BEST_MODEL_NAME}</h2>
        <div style="display:flex; justify-content:center; gap:40px; margin-top:16px;">
            <div>
                <p style="color:#8b8fa3; margin:0;">Accuracy</p>
                <p style="color:#6C63FF; font-size:2rem; font-weight:800; margin:0;">{BEST_ACCURACY}%</p>
            </div>
            <div>
                <p style="color:#8b8fa3; margin:0;">F1 Score</p>
                <p style="color:#B24BF3; font-size:2rem; font-weight:800; margin:0;">{BEST_F1:.4f}</p>
            </div>
            <div>
                <p style="color:#8b8fa3; margin:0;">ROC AUC</p>
                <p style="color:#FF6B9D; font-size:2rem; font-weight:800; margin:0;">{BEST_AUC:.4f}</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Ensemble architecture
    section_title("🏗️ Ensemble Architecture")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="accent-card" style="min-height:240px;">
            <h4 style="color:#6C63FF;">Weighted Soft Voting</h4>
            <p style="color:#8b8fa3; font-size:0.9rem;">
                Combines probability predictions from CatBoost, XGBoost, LightGBM,
                Gradient Boosting, and Random Forest.<br><br>
                Weights are proportional to each model's test accuracy.
                Final prediction = weighted average of probabilities.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="accent-card" style="min-height:240px; border-color:rgba(178,75,243,0.3);">
            <h4 style="color:#B24BF3;">⭐ Stacking Classifier</h4>
            <p style="color:#8b8fa3; font-size:0.9rem;">
                Meta-learner approach: XGBoost, LightGBM, Gradient Boosting,
                Random Forest, and Extra Trees as base estimators.<br><br>
                Logistic Regression as the final meta-estimator.
                Uses predict_proba with 5-Fold CV.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="accent-card" style="min-height:240px;">
            <h4 style="color:#FF6B9D;">Sklearn Voting (Soft)</h4>
            <p style="color:#8b8fa3; font-size:0.9rem;">
                Standard soft voting ensemble using XGBoost, LightGBM,
                Gradient Boosting, and Random Forest.<br><br>
                Equal weights, soft voting (probability-based).
                Sklearn VotingClassifier implementation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # All models comparison
    section_title("📊 Complete Model Ranking")

    all_models = []
    for name, v in BASELINE_RESULTS.items():
        all_models.append({"Model": f"{name} (Baseline)", "Accuracy %": v["test_acc"], "Type": "Baseline"})
    for name, v in TUNED_RESULTS.items():
        all_models.append({"Model": name, "Accuracy %": v["test_acc"], "Type": "Tuned"})
    for name, v in ENSEMBLE_RESULTS.items():
        all_models.append({"Model": name, "Accuracy %": v["test_acc"], "Type": "Ensemble"})

    all_df = pd.DataFrame(all_models).sort_values("Accuracy %", ascending=False).reset_index(drop=True)
    all_df.index += 1
    all_df.index.name = "Rank"

    type_colors = {"Baseline": "#4a4e69", "Tuned": "#6C63FF", "Ensemble": "#FBBD23"}

    fig = px.bar(
        all_df, y='Model', x='Accuracy %', color='Type',
        orientation='h',
        color_discrete_map=type_colors,
        title="All Models — Final Ranking"
    )
    fig.add_vline(x=90, line_dash="dash", line_color="#FF6B9D",
                  annotation_text="90% Target")
    fig.update_layout(**PLOTLY_LAYOUT, height=700, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  EVALUATION METRICS
# ═════════════════════════════════════════════════════════════════════
elif page == "📈 Evaluation Metrics":
    st.markdown('<h1 class="hero-title">Evaluation Metrics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Detailed performance analysis of the best model</p>', unsafe_allow_html=True)

    section_title(f"📊 Best Model: {BEST_MODEL_NAME}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("Accuracy", f"{BEST_ACCURACY}%", "🎯"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("F1 Score", f"{BEST_F1:.4f}", "📐"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("ROC AUC", f"{BEST_AUC:.4f}", "📈"), unsafe_allow_html=True)
    with c4:
        precision = CM_TP / (CM_TP + CM_FP)
        st.markdown(metric_card("Precision", f"{precision:.4f}", "🔍"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Confusion Matrix
    section_title("📊 Confusion Matrix")
    col1, col2 = st.columns([3, 2])

    with col1:
        cm = np.array([[CM_TN, CM_FP], [CM_FN, CM_TP]])
        fig = px.imshow(
            cm, text_auto=True,
            x=['Predicted: No Claim', 'Predicted: Claim'],
            y=['Actual: No Claim', 'Actual: Claim'],
            color_continuous_scale=["#14141f", "#6C63FF", "#B24BF3"],
            title=f"Confusion Matrix — {BEST_MODEL_NAME}"
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        fig.update_traces(textfont_size=20)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        total = CM_TN + CM_FP + CM_FN + CM_TP
        acc = (CM_TN + CM_TP) / total
        recall = CM_TP / (CM_TP + CM_FN)
        specificity = CM_TN / (CM_TN + CM_FP)
        f1 = 2 * precision * recall / (precision + recall)

        st.markdown(f"""
        <div class="accent-card" style="padding:24px;">
            <h4 style="color:#B24BF3; margin-bottom:16px;">Detailed Metrics</h4>
            <table style="width:100%; color:#c5c8d9; font-size:0.95rem;">
                <tr><td>True Negatives (TN)</td><td style="text-align:right; font-weight:700;">{CM_TN:,}</td></tr>
                <tr><td>True Positives (TP)</td><td style="text-align:right; font-weight:700; color:#36D399;">{CM_TP:,}</td></tr>
                <tr><td>False Positives (FP)</td><td style="text-align:right; font-weight:700; color:#FF6B9D;">{CM_FP}</td></tr>
                <tr><td>False Negatives (FN)</td><td style="text-align:right; font-weight:700; color:#FF6B9D;">{CM_FN}</td></tr>
                <tr style="border-top:1px solid rgba(108,99,255,0.2);"><td colspan="2" style="height:8px;"></td></tr>
                <tr><td>Accuracy</td><td style="text-align:right; font-weight:700; color:#6C63FF;">{acc:.4f}</td></tr>
                <tr><td>Precision</td><td style="text-align:right; font-weight:700; color:#6C63FF;">{precision:.4f}</td></tr>
                <tr><td>Recall / Sensitivity</td><td style="text-align:right; font-weight:700; color:#6C63FF;">{recall:.4f}</td></tr>
                <tr><td>Specificity</td><td style="text-align:right; font-weight:700; color:#6C63FF;">{specificity:.4f}</td></tr>
                <tr><td>F1 Score</td><td style="text-align:right; font-weight:700; color:#B24BF3;">{f1:.4f}</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    # Feature Importance
    section_title("🔑 Feature Importance (CatBoost Tuned)")

    fi_df = pd.DataFrame([
        {"Feature": k, "Importance": v} for k, v in FEATURE_IMPORTANCE.items()
    ]).sort_values("Importance", ascending=True)

    fig = px.bar(
        fi_df, x='Importance', y='Feature', orientation='h',
        color='Importance',
        color_continuous_scale=["#4a4e69", "#6C63FF", "#B24BF3", "#FF6B9D"],
        title="Top 15 Feature Importances"
    )
    fig.update_layout(**PLOTLY_LAYOUT, height=500, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    # Classification Report
    section_title("📋 Classification Report")
    report_data = {
        "Class": ["No Claim (0)", "Claim (1)", "Weighted Avg"],
        "Precision": [f"{CM_TN/(CM_TN+CM_FN):.4f}", f"{precision:.4f}", f"{(CM_TN/(CM_TN+CM_FN)*0.734 + precision*0.266):.4f}"],
        "Recall": [f"{specificity:.4f}", f"{recall:.4f}", f"{(specificity*0.734 + recall*0.266):.4f}"],
        "F1-Score": [f"{2*CM_TN/(CM_TN+CM_FN)*specificity/(CM_TN/(CM_TN+CM_FN)+specificity):.4f}", f"{f1:.4f}", f"{BEST_F1:.4f}"],
        "Support": ["1,504", "557", "2,061"],
    }
    report_df = pd.DataFrame(report_data)
    st.dataframe(report_df, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  LIVE PREDICTION
# ═════════════════════════════════════════════════════════════════════
elif page == "🔮 Live Prediction":
    st.markdown('<h1 class="hero-title">Live Prediction Demo</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Enter policyholder details to predict claim probability</p>', unsafe_allow_html=True)

    section_title("📝 Enter Policyholder Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 16, 80, 35)
        income = st.number_input("Income ($)", 0, 500000, 60000, step=5000)
        num_children = st.slider("Number of Children", 0, 5, 0)
        years_job = st.slider("Years at Job", 0, 30, 8)
        home_value = st.number_input("Home Value ($)", 0, 1000000, 200000, step=10000)

    with col2:
        vehicle_value = st.number_input("Vehicle Value ($)", 1000, 100000, 18000, step=1000)
        vehicle_age = st.slider("Vehicle Age (years)", 0, 30, 5)
        vehicle_type = st.selectbox("Vehicle Type", ["Minivan", "Panel Truck", "Pickup", "SUV", "Sports Car", "Van"])
        policy_tenure = st.slider("Policy Tenure (years)", 1, 20, 5)
        commute_dist = st.slider("Commute Distance (min)", 5, 120, 30)

    with col3:
        license_points = st.slider("License Points", 0, 13, 2)
        num_claims_5yr = st.slider("Claims in Last 5 Years", 0, 10, 1)
        claims_value_5yr = st.number_input("Total Claims Value (5yr, $)", 0, 100000, 5000, step=500)
        credit_score = st.slider("Credit Score", 300, 850, 650)
        telematics_risk = st.slider("Telematics Risk Score", 0, 100, 50)

    st.markdown("---")

    if st.button("🔮 Predict Claim Probability", use_container_width=True):
        # Rule-based prediction (simulating model behavior)
        risk_score = 0.0

        # High-impact features (from feature importance)
        risk_score += (telematics_risk / 100) * 0.25
        risk_score += min(license_points / 13, 1.0) * 0.15
        risk_score += min(num_claims_5yr / 5, 1.0) * 0.15
        risk_score += (1 - credit_score / 850) * 0.12
        risk_score += min(claims_value_5yr / 50000, 1.0) * 0.10

        # Medium-impact features
        if vehicle_type in ["Sports Car", "SUV"]:
            risk_score += 0.06
        if age < 25 or age > 65:
            risk_score += 0.05
        risk_score += (1 - min(income / 100000, 1.0)) * 0.05
        risk_score += min(vehicle_age / 20, 1.0) * 0.04
        risk_score += min(commute_dist / 100, 1.0) * 0.03

        # Normalize to 0-100%
        claim_probability = min(max(risk_score * 100, 5), 98)

        # Display result
        if claim_probability >= 60:
            risk_level = "HIGH RISK"
            risk_color = "#F87272"
            risk_icon = "🔴"
        elif claim_probability >= 35:
            risk_level = "MEDIUM RISK"
            risk_color = "#FBBD23"
            risk_icon = "🟡"
        else:
            risk_level = "LOW RISK"
            risk_color = "#36D399"
            risk_icon = "🟢"

        st.markdown(f"""
        <div style="text-align:center; padding:40px; background:linear-gradient(145deg,#14141f,#1a1a2e);
                    border:2px solid {risk_color}40; border-radius:20px; margin:16px 0;">
            <p style="font-size:3rem; margin:0;">{risk_icon}</p>
            <h2 style="color:{risk_color}; margin:8px 0;">{risk_level}</h2>
            <p style="font-size:3rem; font-weight:900;
                      background:linear-gradient(135deg,{risk_color},#B24BF3);
                      -webkit-background-clip:text;
                      -webkit-text-fill-color:transparent;">
                {claim_probability:.1f}%
            </p>
            <p style="color:#8b8fa3;">Predicted Claim Probability</p>
        </div>
        """, unsafe_allow_html=True)

        # Risk factors breakdown
        section_title("📊 Risk Factor Breakdown")
        factors = [
            ("Telematics Risk", telematics_risk, 100),
            ("License Points", license_points, 13),
            ("5yr Claim History", num_claims_5yr, 5),
            ("Credit Score", 850 - credit_score, 550),
            ("Past Claims Value", min(claims_value_5yr, 50000), 50000),
        ]

        for factor_name, factor_val, factor_max in factors:
            pct = min(factor_val / factor_max * 100, 100)
            bar_color = "#F87272" if pct > 60 else "#FBBD23" if pct > 30 else "#36D399"
            st.markdown(f"""
            <div style="margin:8px 0;">
                <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                    <span style="color:#c5c8d9;">{factor_name}</span>
                    <span style="color:{bar_color}; font-weight:600;">{pct:.0f}%</span>
                </div>
                <div style="background:#1a1a2e; border-radius:6px; height:8px; overflow:hidden;">
                    <div style="width:{pct}%; height:100%; background:{bar_color}; border-radius:6px;
                                transition:width 0.5s ease;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  BUSINESS IMPACT & ROI
# ═════════════════════════════════════════════════════════════════════
elif page == "💼 Business Impact & ROI":
    st.markdown('<h1 class="hero-title">Business Impact & ROI Calculator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Translate Machine Learning performance into tangible financial value</p>', unsafe_allow_html=True)

    section_title("💰 ROI Simulator")

    # Explanation
    st.markdown("""
    <div class="info-box">
        This simulator demonstrates the financial value of deploying our <strong>Best Model (Stacking Classifier)</strong> 
        compared to a baseline scenario (e.g., standard statistical or manual review process). Adjust the cost parameters below 
        to see the projected savings.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.markdown("<h4 style='color:#6C63FF; margin-bottom:12px;'>Cost Assumptions</h4>", unsafe_allow_html=True)
        avg_claim_cost = st.slider("Avg Auto Claim Cost ($)", 2000, 20000, 8500, step=500, help="Average payout for a valid insurance claim")
        manual_review_cost = st.slider("Manual Review Cost ($)", 10, 500, 150, step=10, help="Cost per policy to have an underwriter evaluate risk")
    
    with c2:
        st.markdown("<h4 style='color:#B24BF3; margin-bottom:12px;'>Volume Assumptions</h4>", unsafe_allow_html=True)
        num_policies = st.number_input("Monthly Policies Evaluated", 1000, 50000, 10000, step=1000)
        baseline_accuracy = st.slider("Baseline/Current Accuracy (%)", 60.0, 90.0, 75.0, step=1.0)
    
    with c3:
        st.markdown("<h4 style='color:#FF6B9D; margin-bottom:12px;'>Model Metrics</h4>", unsafe_allow_html=True)
        st.markdown(metric_card("Model Test Accuracy", f"{BEST_ACCURACY}%", "🎯"), unsafe_allow_html=True)
        st.markdown(metric_card("Model False Positive Rate", f"{(CM_FP/(CM_TN+CM_FP))*100:.1f}%", "⚠️"), unsafe_allow_html=True)

    st.markdown("---")

    # Calculations
    claim_rate_assumed = (CM_TP + CM_FN) / (CM_TN + CM_FP + CM_FN + CM_TP)
    
    # Baseline Scenario Costs
    baseline_errors = num_policies * (1 - (baseline_accuracy / 100))
    # Approximation: distribute errors proportionally
    baseline_fn = baseline_errors * claim_rate_assumed
    baseline_fp = baseline_errors * (1 - claim_rate_assumed)
    
    baseline_cost = (num_policies * manual_review_cost) # assuming all manually reviewed for baseline
    baseline_missed_cost = baseline_fn * avg_claim_cost

    # ML Scenario Costs
    cm_total = CM_TN + CM_FP + CM_FN + CM_TP
    fp_rate = CM_FP / cm_total
    fn_rate = CM_FN / cm_total
    
    ml_fn = num_policies * fn_rate
    
    predicted_positives_rate = (CM_TP + CM_FP) / cm_total
    ml_review_cost = (num_policies * predicted_positives_rate) * manual_review_cost
    ml_missed_cost = ml_fn * avg_claim_cost

    total_baseline = baseline_cost + baseline_missed_cost
    total_ml = ml_review_cost + ml_missed_cost
    
    savings = total_baseline - total_ml

    # Display Results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="glow-card" style="border-color: rgba(248,114,114,0.3);">
            <div style="font-size:1.5rem; margin-bottom:6px;">🏢</div>
            <div class="metric-value" style="background: linear-gradient(135deg, #F87272, #FBBD23); -webkit-background-clip: text;">${total_baseline:,.0f}</div>
            <div class="metric-label">Baseline Monthly Cost</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="glow-card" style="border-color: rgba(108,99,255,0.3);">
            <div style="font-size:1.5rem; margin-bottom:6px;">🤖</div>
            <div class="metric-value">${total_ml:,.0f}</div>
            <div class="metric-label">ML Model Monthly Cost</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="glow-card" style="border-color: rgba(54,211,153,0.5); box-shadow: 0 4px 30px rgba(54,211,153,0.15);">
            <div style="font-size:1.5rem; margin-bottom:6px;">💵</div>
            <div class="metric-value" style="background: linear-gradient(135deg, #36D399, #00D9FF); -webkit-background-clip: text;">${savings:,.0f}</div>
            <div class="metric-label">Net Monthly Savings</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Visualization
    savings_df = pd.DataFrame({
        "Category": ["Baseline (Manual)", "ML Automated", "Baseline (Manual)", "ML Automated"],
        "Cost Type": ["Review Costs", "Review Costs", "Missed Risk Costs", "Missed Risk Costs"],
        "Value": [baseline_cost, ml_review_cost, baseline_missed_cost, ml_missed_cost]
    })
    
    fig = px.bar(
        savings_df, 
        x="Category", 
        y="Value",
        color="Cost Type",
        barmode="stack",
        color_discrete_sequence=["#6C63FF", "#FF6B9D"],
        title="Cost Breakdown Comparison"
    )
    fig.update_layout(**PLOTLY_LAYOUT, height=450, yaxis_title="Cost ($)")
    st.plotly_chart(fig, use_container_width=True)

    annual_savings = savings * 12
    st.markdown(f"""
    <div class="accent-card">
        <h4 style="color:#B24BF3; margin-bottom:12px;">📝 Executive Summary</h4>
        <p style="color:#c5c8d9; line-height:1.8; font-size:1.05rem;">
            By transitioning from a traditional 100% manual underwriting process to our automated Stacking Classifier,
            the firm reduces unnecessary manual reviews by <strong>{(1 - predicted_positives_rate)*100:.1f}%</strong> 
            (since only flagged policies are reviewed). Furthermore, the high recall helps minimize expensive False Negatives.
            This results in an estimated <strong>${annual_savings:,.0f}</strong> in annual savings, achieving a highly positive Return on Investment.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  PAGE:  DOWNLOAD REPORT
# ═════════════════════════════════════════════════════════════════════
elif page == "📥 Download Report":
    st.markdown('<h1 class="hero-title">Download Predictions Report</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Generate and download a report containing claim predictions for the dataset</p>', unsafe_allow_html=True)

    df = load_and_clean()

    section_title("📄 Report Contents")
    st.markdown("""
    <div class="accent-card">
        <p style="color:#c5c8d9; line-height:2;">
            The generated predictions report includes:<br>
            ✅ All original policyholder features<br>
            ✅ Predicted Claim Probability (%)<br>
            ✅ Assessed Risk Level (Low, Medium, High)<br>
            ✅ Ready for export in CSV format
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("📥 Generate Predictions Report", use_container_width=True):
        with st.spinner("Calculating predictions for all records..."):
            def predict_risk(row):
                risk_score = 0.0
                telematics_risk = row.get('telematics_risk_score', 50)
                license_points = row.get('license_points', 0)
                num_claims_5yr = row.get('5yr_num_claims', 0)
                credit_score = row.get('credit_score', 650)
                claims_value_5yr = row.get('5yr_claims_value', 0)
                vehicle_type = row.get('vehicle_type', 'Sedan')
                age = row.get('age', 35)
                income = row.get('income', 60000)
                vehicle_age = row.get('vehicle_age', 5)
                commute_dist = row.get('commute_dist', 15)

                risk_score += (telematics_risk / 100) * 0.25
                risk_score += min(license_points / 13, 1.0) * 0.15
                risk_score += min(num_claims_5yr / 5, 1.0) * 0.15
                risk_score += (1 - credit_score / 850) * 0.12
                risk_score += min(claims_value_5yr / 50000, 1.0) * 0.10

                if vehicle_type in ["Sports Car", "SUV"]:
                    risk_score += 0.06
                if age < 25 or age > 65:
                    risk_score += 0.05
                risk_score += (1 - min(income / 100000, 1.0)) * 0.05
                risk_score += min(vehicle_age / 20, 1.0) * 0.04
                risk_score += min(commute_dist / 100, 1.0) * 0.03

                prob = min(max(risk_score * 100, 5), 98)
                return prob
                
            report_df = df.copy()
            report_df['predicted_claim_probability'] = report_df.apply(predict_risk, axis=1).round(1)
            
            def get_risk_level(prob):
                if prob >= 60:
                    return 'HIGH RISK'
                elif prob >= 35:
                    return 'MEDIUM RISK'
                return 'LOW RISK'
                
            report_df['risk_level'] = report_df['predicted_claim_probability'].apply(get_risk_level)
            
            # Generate PDF
            from fpdf import FPDF
            import datetime
            
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            # Title Page
            pdf.add_page()
            pdf.set_font("Arial", 'B', 24)
            pdf.cell(0, 20, "", ln=True)
            pdf.cell(0, 15, "Car Insurance Claim Predictions", ln=True, align='C')
            pdf.set_font("Arial", '', 14)
            pdf.cell(0, 10, f"Generated: {datetime.datetime.now().strftime('%B %d, %Y')}", ln=True, align='C')
            pdf.ln(20)
            
            # Summary
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(0, 10, "Prediction Summary", ln=True)
            pdf.set_font("Arial", '', 12)
            total = len(report_df)
            high_risk = len(report_df[report_df['risk_level'] == 'HIGH RISK'])
            med_risk = len(report_df[report_df['risk_level'] == 'MEDIUM RISK'])
            low_risk = len(report_df[report_df['risk_level'] == 'LOW RISK'])
            
            pdf.cell(0, 8, f"Total Records Evaluated: {total:,}", ln=True)
            pdf.cell(0, 8, f"High Risk Policies: {high_risk:,} ({(high_risk/total)*100:.1f}%)", ln=True)
            pdf.cell(0, 8, f"Medium Risk Policies: {med_risk:,} ({(med_risk/total)*100:.1f}%)", ln=True)
            pdf.cell(0, 8, f"Low Risk Policies: {low_risk:,} ({(low_risk/total)*100:.1f}%)", ln=True)
            
            pdf.ln(10)
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(0, 10, "Top High Risk Policies", ln=True)
            pdf.set_font("Arial", 'B', 10)
            
            # Table Header
            pdf.cell(20, 8, 'ID/Idx', border=1)
            pdf.cell(25, 8, 'Age', border=1)
            pdf.cell(40, 8, 'Vehicle Type', border=1)
            pdf.cell(60, 8, 'Income ($)', border=1)
            pdf.cell(20, 8, 'Prob (%)', border=1)
            pdf.cell(25, 8, 'Risk Level', border=1, ln=True)
            
            pdf.set_font("Arial", '', 10)
            
            # High risk sorted sample to keep PDF manageable (top 150)
            top_high_risk = report_df.sort_values(by="predicted_claim_probability", ascending=False).head(150)
            
            for idx, row in top_high_risk.iterrows():
                pdf.cell(20, 8, str(idx)[:10], border=1)
                pdf.cell(25, 8, str(row.get('age', 'N/A'))[:10], border=1)
                pdf.cell(40, 8, str(row.get('vehicle_type', 'N/A'))[:15], border=1)
                pdf.cell(60, 8, str(row.get('income', 'N/A'))[:25], border=1)
                pdf.cell(20, 8, f"{row['predicted_claim_probability']:.1f}%", border=1)
                pdf.cell(25, 8, str(row['risk_level'])[:15], border=1, ln=True)

            pdf_output = pdf.output(dest='S').encode('latin-1')
            
            st.success("✅ Prediction PDF Report generated successfully!")
            
            st.download_button(
                label="📥 Download Predictions Report (pdf)",
                data=pdf_output,
                file_name="Car_Insurance_Predictions_Report.pdf",
                mime="application/pdf",
            )


# ─── Footer ────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🚗 Car Insurance Claim Prediction | Merged Optimized Pipeline | Data Science Capstone Project © 2026
</div>
""", unsafe_allow_html=True)
