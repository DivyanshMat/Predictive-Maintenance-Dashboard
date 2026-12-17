from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent
ARTIFACTS = BASE / "artifacts"

st.set_page_config(page_title="Machine health | Predictive maintenance", page_icon="◉", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#19252a; --muted:#718087; --line:#e5ebea; --teal:#147d78; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; }
.block-container { max-width:1420px; padding-top:2.2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#f7f9f8; border-right:1px solid var(--line); }
.eyebrow { text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; color:var(--teal); font-weight:700; }
.subtle { color:#718087; font-size:.92rem; }
.metric-note { color:#718087; font-size:.78rem; margin-top:-.8rem; }
div[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
div[data-testid="stMetricLabel"] { color:#718087; }
.stTabs [data-baseweb="tab-list"] { gap:20px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:12px 2px; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; }
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("<div class='eyebrow'>FIELDNOTE / 01</div>", unsafe_allow_html=True)
st.sidebar.title("Machine health")
st.sidebar.caption("Predictive maintenance · AI4I 2020")
if not (ARTIFACTS / "predictions.csv").exists() or not (ARTIFACTS / "metrics.json").exists():
    st.title("Machine health, made visible.")
    st.info("The dashboard needs the prepared UCI dataset. From this project folder, install the requirements and run `python scripts/build_data.py`, then restart the dashboard.")
    st.markdown("Dataset: [UCI AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). The data is synthetic; this is a learning and portfolio project.")
    st.stop()

df = pd.read_csv(ARTIFACTS / "predictions.csv")
metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
st.sidebar.markdown("---")
st.sidebar.markdown("**Explore the evaluation records**")
types = sorted(df["Type"].dropna().unique().tolist())
chosen_types = st.sidebar.multiselect("Machine type", types, default=types)
chosen_risk = st.sidebar.multiselect("Risk level", ["High", "Watch", "Low"], default=["High", "Watch", "Low"])
filtered = df[df["Type"].isin(chosen_types) & df["Risk level"].isin(chosen_risk)].copy()

st.markdown("<div class='eyebrow'>OPERATIONS INTELLIGENCE · PORTFOLIO DEMO</div>", unsafe_allow_html=True)
st.title("Machine health, made visible.")
st.markdown("<p class='subtle'>A clearer view of equipment failure risk, sensor patterns, and where a maintenance team might investigate first.</p>", unsafe_allow_html=True)
st.caption("Evaluation view · Every risk score below comes from a stratified held-out test split. AI4I is synthetic data; scores are classifications, not a real-factory forecast.")

high = int((filtered["Risk level"] == "High").sum())
c1,c2,c3,c4 = st.columns(4)
c1.metric("Records in view", f"{len(filtered):,}")
c2.metric("High risk", f"{high:,}", help="Records with model score ≥ 50%.")
c3.metric("Observed failure rate", f"{metrics['failure_rate']:.1%}", help="Historical label rate across the full dataset.")
c4.metric("Failure recall", f"{metrics['model']['recall']:.1%}", help="Share of failures found at the selected threshold on held-out data.")

tab1,tab2,tab3 = st.tabs(["Overview", "Risk patterns", "Model & impact"])
with tab1:
    left,right = st.columns([1.6,1])
    with left:
        st.subheader("Risk across the evaluation set")
        counts = filtered["Risk level"].value_counts().reindex(["Low","Watch","High"], fill_value=0).rename_axis("Risk level").reset_index(name="Records")
        colors = {"Low":"#76a99d","Watch":"#e9b44c","High":"#ce6254"}
        fig = px.bar(counts, x="Risk level", y="Records", color="Risk level", color_discrete_map=colors)
        fig.update_layout(showlegend=False, height=315, margin=dict(l=0,r=0,t=10,b=0), plot_bgcolor="white", paper_bgcolor="white", yaxis_title="Records", xaxis_title="", font_color="#718087")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Risk bands: Low <20% · Watch 20–49% · High ≥50%. Bands organize review; they are not maintenance directives.")
    with right:
        st.subheader("Signals linked to risk")
        fi = pd.DataFrame(metrics["feature_importance"].items(), columns=["Signal", "Importance"]).sort_values("Importance")
        fig2 = px.bar(fi, x="Importance", y="Signal", orientation="h", color_discrete_sequence=["#147d78"])
        fig2.update_layout(height=315, margin=dict(l=0,r=0,t=10,b=0), plot_bgcolor="white", paper_bgcolor="white", xaxis_title="Relative model importance", yaxis_title="", showlegend=False, font_color="#718087")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Model associations help explain patterns; they do not establish causes.")
    st.subheader("Needs attention")
    attention = filtered[filtered["Risk level"].isin(["High","Watch"])].sort_values("Risk score", ascending=False).head(12)
    if attention.empty:
        st.info("No Watch or High risk records under the current filters.")
    else:
        display = attention.copy()
        display["Risk score"] = (display["Risk score"]*100).round(1).astype(str) + "%"
        cols = [c for c in ["Product ID","Type","Risk level","Risk score","Signal summary","Actual failure"] if c in display]
        st.dataframe(display[cols].rename(columns={"Product ID":"Record","Actual failure":"Observed failure (label)"}), use_container_width=True, hide_index=True)
        st.caption("Suggested next step: review the record’s sensor context and local maintenance procedure. The dataset has no actual maintenance work orders.")
with tab2:
    st.subheader("Sensor context")
    a,b = st.columns(2)
    with a:
        sensor = st.selectbox("Sensor measure", ["Torque [Nm]","Tool wear [min]","Rotational speed [rpm]","Air temperature [K]","Process temperature [K]"])
        hist = px.histogram(filtered, x=sensor, color="Actual failure", barmode="overlay", opacity=.75,
                            color_discrete_map={0:"#9aa9aa",1:"#ce6254"}, labels={"Actual failure":"Observed failure label"})
        hist.update_layout(height=360, margin=dict(l=0,r=0,t=15,b=0), plot_bgcolor="white", paper_bgcolor="white", font_color="#718087")
        st.plotly_chart(hist, use_container_width=True)
        st.caption("Observed labels on held-out records. Overlap shows the limits of any single sensor measure.")
    with b:
        x = st.selectbox("Compare against", [c for c in ["Torque [Nm]","Tool wear [min]","Rotational speed [rpm]","Air temperature [K]","Process temperature [K]"] if c != sensor], index=0)
        scatter = px.scatter(filtered, x=x, y=sensor, color="Risk level", symbol="Actual failure", color_discrete_map=colors, hover_data=["Product ID","Risk score"])
        scatter.update_layout(height=360, margin=dict(l=0,r=0,t=15,b=0), plot_bgcolor="white", paper_bgcolor="white", font_color="#718087")
        st.plotly_chart(scatter, use_container_width=True)
    st.subheader("Record detail")
    if not filtered.empty:
        key = "Product ID" if "Product ID" in filtered else filtered.columns[0]
        selected = st.selectbox("Choose a record", filtered[key].astype(str).tolist())
        row = filtered[filtered[key].astype(str) == selected].iloc[0]
        d1,d2,d3 = st.columns(3)
        d1.metric("Risk score", f"{row['Risk score']:.1%}")
        d2.metric("Risk band", str(row["Risk level"]))
        d3.metric("Observed failure label", "Yes" if row["Actual failure"] else "No")
        st.write({c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in ["Type","Air temperature [K]","Process temperature [K]","Rotational speed [rpm]","Torque [Nm]","Tool wear [min]"] if c in row})
with tab3:
    st.subheader("How useful are the warnings?")
    st.markdown("Model results are measured on held-out records. The prior-only baseline predicts the training-set failure rate, providing a simple reference point.")
    model,base = metrics["model"],metrics["baseline"]
    compare = pd.DataFrame({"Metric":["Precision","Recall","F1","PR-AUC"],"Random forest":[model["precision"],model["recall"],model["f1"],model["pr_auc"]],"Prior baseline":[base["precision"],base["recall"],base["f1"],base["pr_auc"]]})
    st.dataframe(compare.style.format({"Random forest":"{:.3f}","Prior baseline":"{:.3f}"}), use_container_width=True, hide_index=True)
    cm = pd.DataFrame([[model["tn"],model["fp"]],[model["fn"],model["tp"]]], index=["Observed: no failure","Observed: failure"], columns=["Model: no alert","Model: alert"])
    st.subheader("What the model got right and wrong")
    st.dataframe(cm, use_container_width=True)
    st.caption(f"Threshold: {metrics['threshold']:.3f}. {metrics['threshold_note']} False negatives are missed failure-labeled records; false positives are alerts without a failure label. Threshold tuning on the evaluation split is for demonstration; a production workflow would tune it using validation data and operational costs.")
    st.subheader("Illustrative downtime scenario")
    st.caption("An assumption-based scenario only—not measured savings. The dataset contains no costs, downtime, or intervention outcomes.")
    i1,i2,i3,i4 = st.columns(4)
    hours = i1.number_input("Downtime hours / failure", min_value=0.0, value=8.0, step=1.0)
    cost = i2.number_input("Cost per downtime hour ($)", min_value=0.0, value=500.0, step=50.0)
    acted = i3.slider("Share of alerts reviewed", 0, 100, 70) / 100
    intervention = i4.number_input("Intervention cost per review ($)", min_value=0.0, value=250.0, step=25.0)
    alerts = int((df["Risk level"] == "High").sum())
    avoided = alerts * acted * hours * cost
    total_intervention = alerts * acted * intervention
    st.metric("Illustrative gross exposure reviewed", f"${avoided:,.0f}")
    st.caption(f"Scenario arithmetic: {alerts} high-risk test records × {acted:.0%} reviewed × {hours:g} hours × \\${cost:,.0f}/hour = \\${avoided:,.0f} gross exposure. Less assumed intervention cost (\\${total_intervention:,.0f}) = \\${avoided-total_intervention:,.0f} illustrative net scenario. It assumes every acted-on alert avoids one failure, which has not been validated.")

st.markdown("---")
st.caption("Data: UCI AI4I 2020 Predictive Maintenance Dataset · CC BY 4.0 · Synthetic. This portfolio demonstration is not an operational maintenance system.")
