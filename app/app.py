"""NEXUS: credit card fraud detection and risk analytics."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="NEXUS | Fraud Intelligence", page_icon="🛡️", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
NAVY, BLUE, SLATE, LINE, RED = "#0F1F42", "#2450D8", "#334566", "#CBD4E6", "#C62F50"
SPECS = {"Logistic Regression": ("fraud_model.pkl", "threshold.pkl"),
         "Random Forest": ("random_forest_model.pkl", "random_forest_threshold.pkl")}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp {{background:#EBEFF7; color:{NAVY}}}
[data-testid="stHeader"] {{background:transparent}}
.stApp p, .stApp label, .stApp input, .stApp button, h1, h2, h3 {{font-family:'Manrope',sans-serif}}
[data-testid="stMain"] p, [data-testid="stMain"] label {{color:{NAVY}}}
h2,h3 {{color:{NAVY}!important; letter-spacing:-.02em}} h3 {{font-size:1.12rem!important; font-weight:800!important}}
.block-container {{max-width:1260px; padding-top:3.5rem}}
[data-testid="stSidebar"] {{background:#0F1F42}}
[data-testid="stSidebar"] p {{color:#DCE5FA; font-size:.95rem}}
[data-testid="stSidebar"] [role="radiogroup"] label {{padding:11px 13px; border-radius:10px; width:100%}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:#1B3266}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:{BLUE}; font-weight:800}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{color:#fff}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{display:none}}
[data-testid="stSidebar"] .brand {{font-size:1.6rem; font-weight:800; color:#fff}}
[data-testid="stSidebar"] .muted {{color:#B4C4EA}}
.muted {{color:{SLATE}; font-size:.9rem; font-weight:500}}
.hero {{background:linear-gradient(120deg,#0F1F42,#1D3A85); border-radius:18px; padding:28px 30px; margin-bottom:20px}}
.hero h1 {{font-size:1.9rem; padding:0; margin:0 0 6px; color:#fff!important; letter-spacing:-.02em}}
.hero div {{color:#D5E0FF; font-size:.98rem}}
.grid {{display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:6px 0 20px}}
.card {{background:#fff; border:1px solid {LINE}; border-top:4px solid {BLUE}; border-radius:14px; padding:18px; box-shadow:0 8px 22px rgba(15,31,66,.09)}}
.card b {{display:block; font-size:1.95rem; font-weight:800; color:{NAVY}; font-variant-numeric:tabular-nums; margin:6px 0}}
.banner {{border-radius:14px; padding:18px 22px; font-weight:800; font-size:1.2rem; margin:8px 0 16px}}
.bad {{background:#FFE5EA; border:2px solid #E47A90; color:#8E1634}}
.good {{background:#DFF5EC; border:2px solid #62BD97; color:#0B5B3C}}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{background:#fff; border:1px solid {LINE}; border-radius:14px; overflow:hidden; box-shadow:0 8px 22px rgba(15,31,66,.07)}}
[data-testid="stFileUploaderDropzone"] {{border:2px dashed {BLUE}; background:#fff; border-radius:14px; padding:40px}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    out = {}
    for name, (model_file, thr_file) in SPECS.items():
        t = joblib.load(MODELS / thr_file)
        if isinstance(t, dict):
            t = t.get("threshold", next(iter(t.values())))
        out[name] = (joblib.load(MODELS / model_file), float(np.ravel(t)[0]))
    return out


@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "data/demo_evaluation.csv")
    missing = [c for c in FEATURES + ["Class"] if c not in df]
    if missing:
        raise ValueError(f"demo_evaluation.csv is missing columns: {', '.join(missing)}")
    return df.drop_duplicates()  # same as models/train_model.py


@st.cache_data
def split_data(df):
    """60/20/20 stratified split. Must mirror models/train_model.py."""
    train, temp = train_test_split(df, test_size=0.4, stratify=df["Class"], random_state=42)
    _, test = train_test_split(temp, test_size=0.5, stratify=temp["Class"], random_state=42)
    return train, test


def predict(model, X):
    cols = list(getattr(model, "feature_names_in_", FEATURES))
    return model.predict_proba(X[cols])[:, list(model.classes_).index(1)]


@st.cache_data
def evaluate(_models, test):
    rows, scores = [], {}
    y = test["Class"]
    for name, (model, t) in _models.items():
        p = predict(model, test)
        yhat = (p >= t).astype(int)
        scores[name] = p
        rows.append({"Model": name, "Accuracy": accuracy_score(y, yhat),
                     "Precision": precision_score(y, yhat, zero_division=0),
                     "Recall": recall_score(y, yhat, zero_division=0),
                     "F1 Score": f1_score(y, yhat, zero_division=0), "Threshold": t})
    return pd.DataFrame(rows).set_index("Model"), scores


@st.cache_resource
def explainer_for(_model, train):
    prep, clf = _model[:-1], _model[-1]
    background = train[list(getattr(_model, "feature_names_in_", FEATURES))].sample(
        min(500, len(train)), random_state=42)
    return shap.LinearExplainer(clf, transform(prep, background))


def transform(prep, X):
    for _, step in prep.steps:
        if hasattr(step, "transform"):  # samplers act only during fit
            X = step.transform(X)
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><div class="muted">{subtitle}</div></div>', unsafe_allow_html=True)


def cards(items):
    html = "".join(f'<div class="card"><span class="muted">{a}</span><b>{b}</b><span class="muted">{c}</span></div>'
                   for a, b, c in items)
    st.markdown(f'<div class="grid">{html}</div>', unsafe_allow_html=True)


def show(fig, title, height=340):
    fig.update_layout(title=dict(text=title, font_size=15, x=.03), height=height, paper_bgcolor="white",
                      plot_bgcolor="white", font=dict(family="Manrope", color=NAVY, size=13),
                      margin=dict(l=20, r=20, t=60, b=20), legend=dict(orientation="h", y=-.18))
    fig.update_xaxes(tickfont_color=NAVY, title_font_color=NAVY, automargin=True)
    fig.update_yaxes(gridcolor=LINE, tickfont_color=NAVY, title_font_color=NAVY, automargin=True)
    fig.update_layout(title_font_color=NAVY, legend_font_color=NAVY)
    st.plotly_chart(fig, width="stretch", theme=None)


def metric_chart(table):
    long = table[["Accuracy", "Precision", "Recall", "F1 Score"]].reset_index().melt("Model")
    fig = px.bar(long, x="variable", y="value", color="Model", barmode="group",
                 color_discrete_sequence=[BLUE, "#7B61D9"], labels={"variable": "", "value": "Score"})
    fig.update_yaxes(range=[0, 1.05])
    show(fig, "Test set performance")


def class_chart(y):
    fig = go.Figure(go.Pie(labels=["Normal", "Fraud"], values=[(y == 0).sum(), (y == 1).sum()],
                           hole=.68, marker_colors=[BLUE, RED], sort=False))
    show(fig, "Class distribution")


def banner(is_fraud, p, t):
    text = "Flagged as fraud" if is_fraud else "Classified as normal"
    st.markdown(f'<div class="banner {"bad" if is_fraud else "good"}">{text}</div>', unsafe_allow_html=True)
    cards([("Fraud probability", f"{p:.2%}", "Model score"), ("Decision threshold", f"{t:.4f}", "Saved from validation")])
    fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".2f"},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if is_fraud else BLUE},
                                        "threshold": {"value": t * 100, "line": {"color": NAVY, "width": 4}}}))
    show(fig, "Risk score (dark line marks the threshold)", 260)


def pick(test, key):
    a, b = st.columns([1, 2])
    group = a.selectbox("Show", ["Fraud cases", "Normal cases", "All transactions"], key=key + "g")
    pool = test if group.startswith("All") else test[test["Class"] == int(group.startswith("Fraud"))]
    idx = b.selectbox("Transaction (dataset row)", pool.index[:1000],
                      format_func=lambda i: f"Row {i}  |  Amount {test.at[i, 'Amount']:,.2f}", key=key + "i")
    return test.loc[[idx]]


with st.sidebar:
    st.markdown('<div class="brand">🛡️ NEXUS</div><div class="muted">Fraud detection and risk analytics</div><br>',
                unsafe_allow_html=True)
    PAGES = {"Executive Overview": "dashboard", "Model Intelligence": "psychology",
             "Transaction Scanner": "search", "Fraud Analytics": "monitoring",
             "Bulk Detection": "upload_file", "Explainable AI": "lightbulb"}
    page = st.radio("Navigation", list(PAGES), format_func=lambda x: f":material/{PAGES[x]}: {x}",
                    label_visibility="collapsed")

try:
    models = load_models()
    df = load_data()
    train, test = split_data(df)
    table, scores = evaluate(models, test)
except Exception as e:
    st.error(f"NEXUS could not load the data or models. Check the data/ and models/ folders.\n\n{type(e).__name__}: {e}")
    st.stop()

y = test["Class"]
primary, pt = models["Logistic Regression"]

if page == "Executive Overview":
    header("Executive overview", "Dataset health and held-out model performance. Historical data, not a live feed.")
    cards([("Total transactions", f"{len(df):,}", "Duplicates removed"),
           ("Fraud cases", f"{int(df.Class.sum()):,}", "Labelled ground truth"),
           ("Fraud rate", f"{df.Class.mean():.3%}", "Highly imbalanced"),
           ("Logistic Regression F1", f"{table.loc['Logistic Regression', 'F1 Score']:.3f}", "Test set")])
    ratio = round(len(df) / max(int(df.Class.sum()), 1))
    dots = "".join(f'<i style="width:9px;height:9px;border-radius:50%;background:{RED if i == 0 else "#AAB8D8"}"></i>'
                   for i in range(min(ratio, 1200)))
    st.markdown(f'<div class="card" style="margin-bottom:20px"><b>1 in {ratio:,} transactions is fraud</b>'
                f'<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:10px">{dots}</div></div>',
                unsafe_allow_html=True)
    a, b = st.columns([3, 2])
    with a:
        metric_chart(table)
    with b:
        class_chart(df.Class)
    st.subheader("Model status")
    cards([(n, "Loaded", f"Threshold {t:.4f}, F1 {table.loc[n, 'F1 Score']:.3f}") for n, (_, t) in models.items()])
    st.subheader("Dataset summary")
    summary = df.groupby("Class").Amount.agg(["count", "mean", "median", "max"]).rename(index={0: "Normal", 1: "Fraud"})
    st.dataframe(summary.round(2), width="stretch")

elif page == "Model Intelligence":
    header("Model intelligence", f"Both models scored on the same {len(test):,} unseen transactions.")
    metric_chart(table)
    st.dataframe(table.style.format("{:.4f}"), width="stretch")
    fig = go.Figure()
    for (name, p), color in zip(scores.items(), [BLUE, "#7B61D9"]):
        prec, rec, _ = precision_recall_curve(y, p)
        fig.add_scatter(x=rec, y=prec, line_color=color, name=f"{name} (AP {average_precision_score(y, p):.3f})")
    fig.update_xaxes(title="Recall")
    fig.update_yaxes(title="Precision")
    show(fig, "Precision-recall curve", 400)
    for col, (name, (_, t)) in zip(st.columns(2), models.items()):
        with col:
            cm = confusion_matrix(y, (scores[name] >= t).astype(int), labels=[0, 1])
            fig = px.imshow(cm, text_auto=True, x=["Normal", "Fraud"], y=["Normal", "Fraud"],
                            color_continuous_scale=["#F5F7FF", "#8EA6F4"], labels=dict(x="Predicted", y="Actual"))
            fig.update_coloraxes(showscale=False)
            show(fig, name)
    path = MODELS / "model_comparison.csv"
    if path.exists():
        comp = pd.read_csv(path)
        time_col = next((c for c in comp if "time" in c.lower()), None)
        if time_col:
            show(px.bar(comp, x=comp.columns[0], y=time_col, color_discrete_sequence=[BLUE]), "Training time")
    st.subheader("Trade-offs")
    for metric, meaning in [("Precision", "fewer legitimate customers are wrongly flagged"),
                            ("Recall", "less fraud slips through")]:
        best = table[metric].idxmax()
        st.write(f"**{best}** leads on {metric.lower()} ({table.loc[best, metric]:.3f}), so {meaning}.")
    st.write("Accuracy is misleading here: predicting every transaction as normal would still score "
             f"{1 - y.mean():.3%}. Logistic Regression is simpler to explain; Random Forest can capture "
             "non-linear patterns at a higher compute cost.")

elif page == "Transaction Scanner":
    header("Transaction scanner", "Inspect a single unseen test transaction with the primary model.")
    row = pick(test, "scan")
    p = predict(primary, row)[0]
    banner(p >= pt, p, pt)
    st.write(f"Actual label: **{'Fraud' if row.Class.iloc[0] == 1 else 'Normal'}**")
    st.dataframe(row[FEATURES].T.set_axis(["Value"], axis=1), width="stretch", height=420)

elif page == "Fraud Analytics":
    header("Fraud analytics", "Where fraud sits in the data and how each model handles it.")
    name = st.radio("Model", list(models), horizontal=True)
    yhat = (scores[name] >= models[name][1]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    cards([("True positives", f"{tp:,}", "Fraud caught"), ("False positives", f"{fp:,}", "False alarms"),
           ("True negatives", f"{tn:,}", "Correctly cleared"), ("False negatives", f"{fn:,}", "Fraud missed")])
    a, b = st.columns(2)
    with a:
        class_chart(y)
    with b:
        show(px.bar(x=["Caught", "Missed", "False alarm"], y=[tp, fn, fp], labels={"x": "", "y": "Transactions"},
                    color_discrete_sequence=[BLUE]), "Fraud detection outcomes")
    edges = np.linspace(0, np.log10(df.Amount.max() + 1), 41)
    mids = 10 ** ((edges[:-1] + edges[1:]) / 2) - 1
    fig = go.Figure()
    for label, cls, color in [("Normal", 0, BLUE), ("Fraud", 1, RED)]:
        h = np.histogram(np.log10(df.loc[df.Class == cls, "Amount"] + 1), bins=edges)[0]
        fig.add_scatter(x=mids, y=h / max(h.sum(), 1), name=label, line_color=color)
    fig.update_xaxes(type="log", title="Amount (log scale)")
    fig.update_yaxes(title="Share of class", tickformat=".0%")
    show(fig, "Transaction amounts by class")

elif page == "Bulk Detection":
    header("Bulk detection", "Upload a CSV with Time, V1 to V28 and Amount. Extra columns are kept.")
    sample = DATA / "sample_transactions.csv"
    if sample.exists():
        st.download_button("Download sample CSV", sample.read_bytes(), "sample_transactions.csv")
    file = st.file_uploader("Drop your transaction file here", type="csv")
    if file is None:
        st.info("No file yet. Upload a CSV to score it with Logistic Regression.")
        st.stop()
    try:
        data = pd.read_csv(file)
    except Exception as e:
        st.error(f"This file could not be read as CSV: {e}")
        st.stop()
    missing = [c for c in FEATURES if c not in data]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()
    X = data[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if X.empty or X.isna().any().any():
        st.error(f"The file is empty or has {int(X.isna().any(axis=1).sum())} rows with blank or non-numeric values.")
        st.stop()
    p = predict(primary, X)
    report = data.assign(Fraud_Probability=p, Prediction=np.where(p >= pt, "Fraud", "Normal"),
                         Risk_Band=np.select([p >= pt, p >= pt / 2], ["High", "Medium"], "Low"))
    flagged = report[p >= pt].sort_values("Fraud_Probability", ascending=False)
    cards([("Scored", f"{len(report):,}", "Transactions"), ("Flagged", f"{len(flagged):,}", "At or above threshold"),
           ("Flag rate", f"{len(flagged) / len(report):.2%}", "Of this file"),
           ("Flagged amount", f"{X.loc[p >= pt, 'Amount'].sum():,.2f}", "Sum of Amount")])
    st.caption(f"Risk bands are a heuristic: High is at or above {pt:.4f}, Medium at least half of it, Low below that.")
    st.subheader("Suspicious transactions")
    if flagged.empty:
        st.success("No transactions reached the decision threshold.")
    else:
        lead = ["Fraud_Probability", "Risk_Band", "Time", "Amount"]
        st.dataframe(flagged[lead].head(500), width="stretch")
    st.download_button("Download full report", report.to_csv(index=False), "nexus_fraud_report.csv", "text/csv")

else:
    header("Explainable AI", "SHAP contributions for the Logistic Regression decision.")
    row = pick(test, "xai")
    p = predict(primary, row)[0]
    banner(p >= pt, p, pt)
    try:
        cols = list(getattr(primary, "feature_names_in_", FEATURES))
        z = transform(primary[:-1], row[cols])
        values = np.asarray(explainer_for(primary, train).shap_values(z))[0]
        try:
            names = [n.split("__")[-1] for n in primary[:-1].get_feature_names_out()]
        except Exception:
            names = cols if len(cols) == len(values) else [f"Feature {i}" for i in range(len(values))]
        impact = pd.DataFrame({"Feature": names, "SHAP": values})
        top = impact.reindex(impact.SHAP.abs().sort_values(ascending=False).index).head(12)
        fig = go.Figure(go.Bar(x=top.SHAP[::-1], y=top.Feature[::-1], orientation="h",
                               marker_color=[RED if v > 0 else BLUE for v in top.SHAP[::-1]]))
        fig.update_xaxes(title="Change in log-odds of fraud")
        show(fig, "Top 12 feature contributions", 460)
        up = ", ".join(impact[impact.SHAP > 0].nlargest(3, "SHAP").Feature) or "none"
        down = ", ".join(impact[impact.SHAP < 0].nsmallest(3, "SHAP").Feature) or "none"
        st.write(f"**Pushed towards fraud:** {up}.  \n**Pushed towards normal:** {down}.")
        st.write(f"The combined score is {p:.2%}, {'at or above' if p >= pt else 'below'} the {pt:.4f} threshold. "
                 "V1 to V28 are anonymised PCA components, so they have no direct business meaning.")
    except Exception as e:
        st.error(f"SHAP could not explain this model: {e}")
