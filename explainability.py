import os
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings("ignore")

FEATURE_FRIENDLY_NAMES = {
    "num__tenure": "Account Tenure",
    "num__MonthlyCharges": "Monthly Charges",
    "num__TotalCharges": "Lifetime Total Charges",
    "num__SeniorCitizen": "Senior Citizen Status",
    "cat__gender_Male": "Gender (Male)",
    "cat__Partner_Yes": "Has Partner",
    "cat__Dependents_Yes": "Has Dependents",
    "cat__PhoneService_Yes": "Phone Service",
    "cat__MultipleLines_No phone service": "No Phone Service",
    "cat__MultipleLines_Yes": "Multiple Phone Lines",
    "cat__InternetService_Fiber optic": "Fiber Optic Internet",
    "cat__InternetService_No": "No Internet Service",
    "cat__OnlineSecurity_No internet service": "No Internet (Online Security)",
    "cat__OnlineSecurity_Yes": "Online Security Pack",
    "cat__OnlineBackup_No internet service": "No Internet (Online Backup)",
    "cat__OnlineBackup_Yes": "Cloud Backup Service",
    "cat__DeviceProtection_No internet service": "No Internet (Device Protection)",
    "cat__DeviceProtection_Yes": "Device Protection Plan",
    "cat__TechSupport_No internet service": "No Internet (Tech Support)",
    "cat__TechSupport_Yes": "Premium Tech Support",
    "cat__StreamingTV_No internet service": "No Internet (Streaming TV)",
    "cat__StreamingTV_Yes": "Streaming TV Package",
    "cat__StreamingMovies_No internet service": "No Internet (Streaming Movies)",
    "cat__StreamingMovies_Yes": "Streaming Movies Package",
    "cat__Contract_One year": "One-Year Contract",
    "cat__Contract_Two year": "Two-Year Contract Commitment",
    "cat__PaperlessBilling_Yes": "Paperless Billing",
    "cat__PaymentMethod_Credit card (automatic)": "Auto-Pay: Credit Card",
    "cat__PaymentMethod_Electronic check": "Payment Method: Electronic Check",
    "cat__PaymentMethod_Mailed check": "Payment Method: Mailed Check"
}

def load_model_pipeline(model_path="churnguard_random_forest.pkl"):
    """Load the trained scikit-learn pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path.resolve()}")
    try:
        return joblib.load(path)
    except Exception:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)

def clean_feature_label(feat_name, customer_row=None):
    """Translates pipeline feature names into readable enterprise labels."""
    if feat_name in FEATURE_FRIENDLY_NAMES:
        return FEATURE_FRIENDLY_NAMES[feat_name]
    
    clean = feat_name.replace("num__", "").replace("cat__", "")
    if "_" in clean:
        parts = clean.split("_", 1)
        return f"{parts[0]}: {parts[1]}"
    return clean

def map_driver_tag(raw_feature, value, customer_dict):
    """Maps a SHAP feature to Playbook Driver Tags from company_docs."""
    contract = customer_dict.get("Contract", "")
    pay_method = customer_dict.get("PaymentMethod", "")
    internet = customer_dict.get("InternetService", "")
    monthly = float(customer_dict.get("MonthlyCharges", 0))
    tenure = int(customer_dict.get("tenure", 0))
    sec = customer_dict.get("OnlineSecurity", "")
    tech = customer_dict.get("TechSupport", "")
    backup = customer_dict.get("OnlineBackup", "")
    device = customer_dict.get("DeviceProtection", "")
    senior = int(customer_dict.get("SeniorCitizen", 0))
    paperless = customer_dict.get("PaperlessBilling", "")

    if "Contract" in raw_feature:
        if contract == "Month-to-month":
            return "CONTRACT_MTM", "No lock-in contract allows rapid switching to competitors"
    if "PaymentMethod" in raw_feature and "Electronic check" in raw_feature:
        return "ECHECK_PAYMENT", "Electronic check friction: manual payments and higher default/churn tendency"
    if "InternetService" in raw_feature and "Fiber" in raw_feature:
        return "FIBER_PRICE", "Fiber optic premium pricing perceived as high without enough value realization"
    if "MonthlyCharges" in raw_feature and monthly >= 70:
        return "HIGH_BILL", f"High recurring monthly bill (${monthly:.2f}/mo)"
    if "tenure" in raw_feature and tenure <= 12:
        return "LOW_TENURE", f"Early-tenure vulnerability ({tenure} months with provider)"
    if "TechSupport" in raw_feature and tech == "No":
        return "NO_TECHSUPPORT", "Lacks dedicated technical support during service friction"
    if "OnlineSecurity" in raw_feature and sec == "No":
        return "NO_SECURITY", "Missing online security protection, lower bundle stickiness"
    if ("OnlineBackup" in raw_feature and backup == "No") or ("DeviceProtection" in raw_feature and device == "No"):
        return "NO_BACKUP_DEVICE", "Absence of digital safeguard add-ons weakens service retention"
    if "SeniorCitizen" in raw_feature and senior == 1:
        return "SENIOR", "Senior customer requiring simplified billing and proactive support"
    if "PaperlessBilling" in raw_feature and paperless == "Yes":
        return "PAPERLESS_BILLING", "Digital-only invoices can lead to billing surprise without proactive notice"
    
    return "GENERAL_DRIVER", "Contribution to churn risk classification"

def analyze_customer(model, customer_df):
    """
    Computes churn probability, prediction, risk tier, and local SHAP explanation.
    """
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    
    probability = float(model.predict_proba(customer_df)[0, 1])
    prediction = int(model.predict(customer_df)[0])
    
    if probability >= 0.70:
        risk_tier = "High Risk"
        action_priority = "Priority Outbound Call by Senior Retention Specialist"
        badge_color = "#EF4444"
    elif probability >= 0.40:
        risk_tier = "Medium Risk"
        action_priority = "Proactive Retention Offer via SMS / Email / App Notification"
        badge_color = "#F59E0B"
    else:
        risk_tier = "Low Risk"
        action_priority = "Standard Account Servicing & Relationship Nurturing"
        badge_color = "#10B981"
        
    transformed = preprocessor.transform(customer_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
        
    explainer = shap.TreeExplainer(classifier)
    raw_shap = explainer.shap_values(transformed)
    
    if isinstance(raw_shap, list):
        shap_values = np.asarray(raw_shap[1])[0]
    elif raw_shap.ndim == 3:
        shap_values = raw_shap[0, :, 1]
    else:
        shap_values = raw_shap[0]
        
    feature_names = list(preprocessor.get_feature_names_out())
    cust_dict = customer_df.iloc[0].to_dict()
    
    shap_records = []
    for raw_feat, val in zip(feature_names, shap_values):
        friendly = clean_feature_label(raw_feat, cust_dict)
        tag, desc = map_driver_tag(raw_feat, val, cust_dict)
        direction = "Pushes toward Churn" if val > 0.0001 else "Pushes away from Churn (Loyalty Anchor)" if val < -0.0001 else "Neutral"
        shap_records.append({
            "RawFeature": raw_feat,
            "Feature": friendly,
            "SHAP": float(val),
            "AbsImpact": abs(float(val)),
            "Direction": direction,
            "DriverTag": tag,
            "Description": desc,
            "Sign": 1 if val > 0 else (-1 if val < 0 else 0)
        })
        
    shap_df = pd.DataFrame(shap_records).sort_values("AbsImpact", ascending=False)
    
    top_churn_drivers = shap_df[shap_df["SHAP"] > 0].head(5).to_dict("records")
    top_retention_anchors = shap_df[shap_df["SHAP"] < 0].head(3).to_dict("records")
    
    return {
        "probability": probability,
        "prediction": prediction,
        "risk_tier": risk_tier,
        "action_priority": action_priority,
        "badge_color": badge_color,
        "shap_df": shap_df,
        "top_churn_drivers": top_churn_drivers,
        "top_retention_anchors": top_retention_anchors
    }

def create_gauge_chart(probability, risk_tier):
    """Creates a high-polish Plotly gauge meter for churn probability."""
    prob_pct = round(probability * 100, 1)
    
    bar_color = "#10B981" if probability < 0.40 else "#F59E0B" if probability < 0.70 else "#EF4444"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 36, "color": "#0F172A", "family": "Inter, sans-serif"}},
        title={"text": f"<b>Churn Probability</b><br><span style='font-size:13px;color:#64748B'>{risk_tier}</span>", 
               "font": {"size": 18, "family": "Inter, sans-serif"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8", "ticksuffix": "%"},
            "bar": {"color": bar_color, "thickness": 0.28},
            "bgcolor": "#F1F5F9",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(16, 185, 129, 0.15)"},
                {"range": [40, 70], "color": "rgba(245, 158, 11, 0.15)"},
                {"range": [70, 100], "color": "rgba(239, 68, 68, 0.15)"}
            ],
            "threshold": {
                "line": {"color": "#1E293B", "width": 3},
                "thickness": 0.75,
                "value": prob_pct
            }
        }
    ))
    
    fig.update_layout(
        height=240,
        margin=dict(l=25, r=25, t=50, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, sans-serif"}
    )
    return fig

def create_shap_horizontal_bar(shap_df, top_n=8):
    """Creates a bidirectional horizontal bar chart for top positive and negative SHAP drivers."""
    top_df = shap_df.head(top_n).copy()
    top_df = top_df.sort_values("SHAP", ascending=True)
    
    colors = ["#EF4444" if val > 0 else "#10B981" for val in top_df["SHAP"]]
    labels = ["+ Churn Risk" if val > 0 else "- Retention Anchor" for val in top_df["SHAP"]]
    
    fig = go.Figure(go.Bar(
        x=top_df["SHAP"],
        y=top_df["Feature"],
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0)
        ),
        text=[f"{val:+.3f}" for val in top_df["SHAP"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:.4f}<extra></extra>"
    ))
    
    max_abs = max(abs(top_df["SHAP"].min()), abs(top_df["SHAP"].max()), 0.05) * 1.35
    
    fig.update_layout(
        title=dict(
            text="<b>Top Feature Contributions (SHAP Values)</b><br><span style='font-size:12px;color:#64748B'>Red: Pushes towards Churn | Green: Pushes towards Staying</span>",
            font=dict(size=15, color="#1E293B")
        ),
        xaxis=dict(
            title="SHAP Value (Impact on Model Log-Odds / Probability)",
            range=[-max_abs, max_abs],
            zeroline=True,
            zerolinecolor="#94A3B8",
            zerolinewidth=2,
            gridcolor="#E2E8F0"
        ),
        yaxis=dict(
            autorange=True,
            tickfont=dict(size=12, color="#1E293B")
        ),
        height=320,
        margin=dict(l=10, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig

def create_risk_distribution_chart(df_scored):
    """Donut chart for batch scoring risk distribution."""
    counts = df_scored["Risk Tier"].value_counts().reset_index()
    counts.columns = ["Risk Tier", "Count"]
    
    color_map = {
        "High Risk": "#EF4444",
        "Medium Risk": "#F59E0B",
        "Low Risk": "#10B981"
    }
    
    fig = px.pie(
        counts,
        names="Risk Tier",
        values="Count",
        color="Risk Tier",
        color_discrete_map=color_map,
        hole=0.55
    )
    fig.update_layout(
        title="<b>Portfolio Churn Risk Breakdown</b>",
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig
