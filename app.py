"""
FinGuard AI - Customer Churn & Credit Risk Predictor

Run with:   streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.auth import create_user, init_db, verify_user
from src.config import DEFAULT_HIGH_CUTOFF, DEFAULT_LOW_CUTOFF, TASKS
from src.data import clean_data, encode_target, missing_columns, prepare
from src.explain import local_contributions, top_drivers_text

st.set_page_config(page_title="FinGuard AI", page_icon="🛡️", layout="wide")

RISK_COLORS = {"Low": "#2e9d5b", "Medium": "#f0a30a", "High": "#d9534f"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def show(fig):
    """st.plotly_chart that works on old and new Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kwargs):
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


@st.cache_data
def load_meta(task: str):
    path = f"models/{task}/meta.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_model(task: str, file: str):
    return joblib.load(f"models/{task}/{file}")


@st.cache_data
def load_test_predictions(task: str):
    return pd.read_csv(f"models/{task}/test_predictions.csv")


@st.cache_data
def load_dataset(path: str):
    return pd.read_csv(path)


def risk_level(p, low, high):
    return "Low" if p < low else ("Medium" if p < high else "High")


def metrics_at(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-score": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
    }


def confusion_fig(y_true, proba, thr, event):
    cm = confusion_matrix(y_true, (proba >= thr).astype(int), labels=[0, 1])
    labels = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
    text = [[f"{labels[i][j]}<br><b>{cm[i][j]}</b>" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=cm, x=[f"Predicted: No {event}", f"Predicted: {event}"],
                               y=[f"Actual: No {event}", f"Actual: {event}"], text=text,
                               texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def importance_fig(rows, title):
    d = pd.DataFrame(rows).head(12).iloc[::-1]
    fig = px.bar(d, x="importance", y="feature", orientation="h", title=title)
    fig.update_traces(marker_color="#d9534f")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10), yaxis_title=None, xaxis_title="Relative importance")
    return fig


# --------------------------------------------------------------------------- #
# Login gate  (nothing below runs until the user is logged in)
# --------------------------------------------------------------------------- #
def login_screen():
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.markdown("<h1 style='text-align:center'>🛡️ FinGuard AI</h1>"
                    "<p style='text-align:center'>Customer Churn &amp; Credit Risk Predictor</p>",
                    unsafe_allow_html=True)
        tab_login, tab_register = st.tabs(["🔑 Login", "📝 Register"])

        with tab_login:
            with st.form("login_form"):
                user = st.text_input("Username", key="login_user")
                pwd = st.text_input("Password", type="password", key="login_pass")
                ok = st.form_submit_button("Log in", type="primary")
            if ok:
                if verify_user(user, pwd):
                    st.session_state["user"] = user.strip().lower()
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
            st.caption("Demo account: **admin** / **admin123**")

        with tab_register:
            with st.form("register_form"):
                new_user = st.text_input("Choose a username", key="reg_user")
                new_pwd = st.text_input("Choose a password (min 6 characters)", type="password", key="reg_pass")
                new_pwd2 = st.text_input("Confirm password", type="password", key="reg_pass2")
                reg = st.form_submit_button("Create account")
            if reg:
                if new_pwd != new_pwd2:
                    st.error("Passwords do not match.")
                else:
                    created, msg = create_user(new_user, new_pwd)
                    (st.success if created else st.error)(msg)


init_db()
if not st.session_state.get("user"):
    login_screen()
    st.stop()

# --------------------------------------------------------------------------- #
# Sidebar (global controls)
# --------------------------------------------------------------------------- #
st.sidebar.title("🛡️ FinGuard AI")
st.sidebar.caption(f"👤 Logged in as **{st.session_state['user']}**")
if st.sidebar.button("Log out"):
    st.session_state.pop("user", None)
    st.rerun()
task = st.sidebar.selectbox("Prediction task", list(TASKS), format_func=lambda t: TASKS[t]["title"])
cfg = TASKS[task]
event = cfg["event"]
meta = load_meta(task)

page = st.sidebar.radio("Page", ["📊 Data & EDA", "🏆 Model comparison", "📁 Bulk scoring", "🧍 Single customer"])

if meta is None:
    st.title(f"FinGuard AI - {cfg['title']}")
    st.error(f"No trained models found for **{task}**. Run these commands in your terminal first:")
    st.code(f"python generate_data.py\npython train.py --task {task}", language="bash")
    st.stop()

model_names = list(meta["models"])
default_idx = model_names.index(meta["best_model"])
model_name = st.sidebar.selectbox("Model", model_names, index=default_idx,
                                  help="Defaults to the model with the best ROC-AUC")
st.sidebar.markdown("**Risk bands**")
low_cut = st.sidebar.slider("Low → Medium above", 0.05, 0.90, DEFAULT_LOW_CUTOFF, 0.05)
high_cut = st.sidebar.slider("Medium → High above", 0.10, 0.95, DEFAULT_HIGH_CUTOFF, 0.05)
if high_cut <= low_cut:
    st.sidebar.warning("High cut-off should be larger than the low cut-off.")
st.sidebar.caption(f"Imbalance handling used in training: **{meta['imbalance']}**"
                   + (" · tuned" if meta.get("tuned") else ""))

pipeline = load_model(task, meta["models"][model_name]["file"])


# --------------------------------------------------------------------------- #
# PAGE 1: EDA
# --------------------------------------------------------------------------- #
def page_eda():
    st.title(f"📊 Data & EDA - {cfg['title']}")
    if not os.path.exists(cfg["data_path"]):
        st.info(f"Training file `{cfg['data_path']}` not found. Run `python generate_data.py`.")
        return
    raw = load_dataset(cfg["data_path"])
    target = cfg["target"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(raw):,}")
    c2.metric("Columns", raw.shape[1])
    c3.metric("Duplicate rows", int(raw.duplicated().sum()))
    c4.metric(f"{event} rate", f"{encode_target(raw[target]).mean():.1%}")

    st.subheader("Class imbalance")
    balance = encode_target(raw[target]).map({0: f"No {event}", 1: event}).value_counts().reset_index()
    balance.columns = ["class", "count"]
    left, right = st.columns([1, 2])
    with left:
        show(px.pie(balance, names="class", values="count", hole=0.5,
                    color="class", color_discrete_map={f"No {event}": "#4c78a8", event: "#d9534f"}))
    with right:
        st.info("Only a small share of customers are positive cases. A model that always predicts "
                f"'No {event}' would still be ~{1 - encode_target(raw[target]).mean():.0%} accurate - "
                "that is why we judge models with **Precision, Recall, F1 and ROC-AUC**, not accuracy.")

    st.subheader("Missing values (before cleaning)")
    cleaned = clean_data(raw, task)             # so text blanks are counted as missing
    miss = cleaned.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        st.success("No missing values.")
    else:
        show(px.bar(x=miss.index, y=miss.values, labels={"x": "column", "y": "missing values"}))

    st.subheader("Explore a feature")
    cleaned[target] = encode_target(cleaned[target])
    feat = st.selectbox("Feature", list(cfg["numeric"]) + list(cfg["categorical"]))
    if feat in cfg["numeric"]:
        d = cleaned.dropna(subset=[feat]).copy()
        d["class"] = d[target].map({0: f"No {event}", 1: event})
        hi = d[feat].quantile(0.99)
        show(px.histogram(d[d[feat] <= hi], x=feat, color="class", barmode="overlay", opacity=0.65, nbins=40,
                          color_discrete_map={f"No {event}": "#4c78a8", event: "#d9534f"},
                          title=f"{feat} (top 1% outliers hidden for readability)"))
    else:
        rate = cleaned.groupby(feat)[target].mean().reset_index()
        rate[target] = rate[target] * 100
        show(px.bar(rate, x=feat, y=target, labels={target: f"{event} rate (%)"},
                    title=f"{event} rate by {feat}"))

    st.subheader("Correlation of numeric features")
    num = cleaned[list(cfg["numeric"]) + [target]]
    corr = num.corr(numeric_only=True)
    show(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"))

    with st.expander("Raw data preview"):
        show_df(raw.head(50))


# --------------------------------------------------------------------------- #
# PAGE 2: Model comparison
# --------------------------------------------------------------------------- #
def page_models():
    st.title(f"🏆 Model comparison - {cfg['title']}")
    st.caption(f"Evaluated on a held-out, stratified test set of {meta['n_test']:,} customers "
               f"(trained on {meta['n_train']:,}). Default decision threshold = 0.5.")

    rows = []
    for name, r in meta["models"].items():
        m = r["metrics"]
        rows.append({"Model": name, "Precision": m["precision"], "Recall": m["recall"], "F1-score": m["f1"],
                     "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "Accuracy": m["accuracy"],
                     "CV ROC-AUC (5-fold)": r.get("cv_roc_auc")})
    table = pd.DataFrame(rows).set_index("Model")
    show_df(table.style.format("{:.3f}", na_rep="-").highlight_max(axis=0, color="#cfe8d5"))
    st.caption("Green = best model for that metric. Note that **accuracy is misleading** on imbalanced data.")

    long = table[["Precision", "Recall", "F1-score", "ROC-AUC"]].reset_index().melt("Model", var_name="Metric")
    fig = px.bar(long, x="Metric", y="value", color="Model", barmode="group", range_y=[0, 1])
    fig.update_layout(height=380, margin=dict(t=10))
    show(fig)

    preds = load_test_predictions(task)
    y = preds["y_true"].to_numpy()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ROC curves")
        f = go.Figure()
        for n in model_names:
            fpr, tpr, _ = roc_curve(y, preds[n])
            f.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{n} (AUC {roc_auc_score(y, preds[n]):.3f})")
        f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Random")
        f.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", height=380,
                        margin=dict(t=10), legend=dict(orientation="h", y=-0.25))
        show(f)
    with c2:
        st.subheader("Precision-Recall curves")
        f = go.Figure()
        for n in model_names:
            p, r, _ = precision_recall_curve(y, preds[n])
            f.add_scatter(x=r, y=p, mode="lines", name=n)
        f.add_hline(y=y.mean(), line_dash="dash", line_color="grey", annotation_text="Baseline (class ratio)")
        f.update_layout(xaxis_title="Recall", yaxis_title="Precision", height=380,
                        margin=dict(t=10), legend=dict(orientation="h", y=-0.25))
        show(f)

    st.subheader(f"Confusion matrix - {model_name}")
    thr = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                    help="Lower threshold = catch more positives (higher recall) but more false alarms (lower precision).")
    left, right = st.columns([1, 1])
    with left:
        show(confusion_fig(y, preds[model_name].to_numpy(), thr, event))
    with right:
        m = metrics_at(y, preds[model_name].to_numpy(), thr)
        for k, v in m.items():
            st.metric(k, f"{v:.3f}")
        st.caption("Try moving the threshold: the precision / recall trade-off is the heart of this project.")

    st.subheader("Key risk drivers (global)")
    tabs = st.tabs(model_names)
    for tab, n in zip(tabs, model_names):
        with tab:
            imp = meta["models"][n]["importance"]
            show(importance_fig(imp, f"Top features - {n}"))
            if n == "Logistic Regression":
                st.caption("For Logistic Regression, importance = |coefficient| on scaled features. "
                           "Positive coefficient raises risk, negative lowers it.")
                signed = pd.DataFrame(imp)[["feature", "signed"]].rename(columns={"signed": "coefficient"})
                show_df(signed.head(10))
            if meta["models"][n].get("best_params"):
                st.caption(f"Tuned hyper-parameters: {meta['models'][n]['best_params']}")


# --------------------------------------------------------------------------- #
# PAGE 3: Bulk scoring
# --------------------------------------------------------------------------- #
def page_bulk():
    st.title(f"📁 Bulk scoring - {cfg['title']}")
    st.write("Upload a CSV of customers. The app cleans the data, engineers features, predicts the "
             f"**{event.lower()} probability**, assigns a risk band and lists the top risk drivers for every customer.")

    up = st.file_uploader("Customer CSV", type=["csv"])
    use_sample = st.checkbox("Use the built-in sample file instead", value=False,
                             disabled=not os.path.exists(cfg["sample_path"]))
    if up is not None:
        df = pd.read_csv(up)
    elif use_sample:
        df = pd.read_csv(cfg["sample_path"])
    else:
        st.info("Upload a file, or tick the sample box. Expected columns: "
                + ", ".join(f"`{c}`" for c in list(cfg["numeric"]) + list(cfg["categorical"])))
        return

    missing = missing_columns(df, task)
    if len(missing) == len(cfg["numeric"]) + len(cfg["categorical"]):
        st.error("None of the expected columns were found. Check the column names of your file.")
        return
    if missing:
        st.warning("Missing columns (will be filled with typical values): " + ", ".join(missing))

    with st.spinner("Scoring..."):
        X = prepare(df, task)
        proba = pipeline.predict_proba(X)[:, 1]
        contrib = local_contributions(pipeline, df, task, meta["reference"])
        drivers = top_drivers_text(contrib, df, task, k=3)

    out = df.copy()
    out["risk_probability"] = proba.round(4)
    out["risk_level"] = [risk_level(p, low_cut, high_cut) for p in proba]
    out["top_risk_drivers"] = drivers

    counts = out["risk_level"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers scored", f"{len(out):,}")
    c2.metric("High risk", int(counts.get("High", 0)))
    c3.metric("Medium risk", int(counts.get("Medium", 0)))
    c4.metric("Average risk", f"{proba.mean():.1%}")

    l, r = st.columns(2)
    with l:
        f = px.histogram(out, x="risk_probability", nbins=30, title="Distribution of risk scores",
                         color_discrete_sequence=["#4c78a8"])
        f.add_vline(x=low_cut, line_dash="dash"); f.add_vline(x=high_cut, line_dash="dash")
        show(f)
    with r:
        cdf = counts.reindex(["Low", "Medium", "High"]).fillna(0).reset_index()
        cdf.columns = ["risk_level", "customers"]
        show(px.bar(cdf, x="risk_level", y="customers", color="risk_level", color_discrete_map=RISK_COLORS,
                    title="Customers per risk band"))

    st.subheader("Scored customers (highest risk first)")
    id_col = cfg["id_col"] if cfg["id_col"] in out.columns else None
    show_cols = ([id_col] if id_col else []) + ["risk_probability", "risk_level", "top_risk_drivers"]
    show_df(out.sort_values("risk_probability", ascending=False)[show_cols],
            column_config={"risk_probability": st.column_config.ProgressColumn(
                "risk_probability", min_value=0.0, max_value=1.0, format="%.2f")})

    st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"finguard_{task}_scored.csv", mime="text/csv")

    # If the uploaded file has the true outcome, show the evaluation metrics
    if cfg["target"] in df.columns:
        st.subheader("Evaluation against the labels in your file")
        y = encode_target(df[cfg["target"]])
        ok = y.notna()
        if ok.sum() > 0 and y[ok].nunique() == 2:
            yy = y[ok].astype(int).to_numpy()
            thr = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05, key="bulk_thr")
            m = metrics_at(yy, proba[ok.to_numpy()], thr)
            cols = st.columns(4)
            for col, (k, v) in zip(cols, m.items()):
                col.metric(k, f"{v:.3f}")
            show(confusion_fig(yy, proba[ok.to_numpy()], thr, event))
            st.caption("If this file overlaps with the training data, these numbers will look better than reality. "
                       "Use the Model comparison page for the honest held-out numbers.")


# --------------------------------------------------------------------------- #
# PAGE 4: Single customer
# --------------------------------------------------------------------------- #
def page_single():
    st.title(f"🧍 Single customer - {cfg['title']}")
    st.write("Enter one customer's details to get an instant risk score and see **why**.")

    with st.form("single_form"):
        values = {}
        cols = st.columns(3)
        i = 0
        for name, spec in cfg["numeric"].items():
            with cols[i % 3]:
                is_float = any(isinstance(spec[k], float) for k in ("min", "max", "default", "step"))
                caster = float if is_float else int
                values[name] = st.number_input(spec["label"], min_value=caster(spec["min"]),
                                               max_value=caster(spec["max"]), value=caster(spec["default"]),
                                               step=caster(spec["step"]), key=f"{task}_{name}")
            i += 1
        for name, spec in cfg["categorical"].items():
            with cols[i % 3]:
                values[name] = st.selectbox(spec["label"], spec["options"],
                                            index=spec["options"].index(spec["default"]), key=f"{task}_{name}")
            i += 1
        submitted = st.form_submit_button("Predict risk", type="primary")

    if not submitted:
        return

    row = pd.DataFrame([values])
    X = prepare(row, task)
    p = float(pipeline.predict_proba(X)[:, 1][0])
    level = risk_level(p, low_cut, high_cut)
    contrib = local_contributions(pipeline, row, task, meta["reference"]).iloc[0]

    left, right = st.columns([1, 1.3])
    with left:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%"},
            title={"text": f"{event} probability"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": RISK_COLORS[level]},
                   "steps": [{"range": [0, low_cut * 100], "color": "#e3f4ea"},
                             {"range": [low_cut * 100, high_cut * 100], "color": "#fdf0d0"},
                             {"range": [high_cut * 100, 100], "color": "#f8dcdb"}]}))
        gauge.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
        show(gauge)
        st.markdown(f"### Risk level: <span style='color:{RISK_COLORS[level]}'>{level}</span>", unsafe_allow_html=True)
        st.caption(f"Model: {model_name}")
    with right:
        st.subheader("Key risk drivers for this customer")
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8).iloc[::-1]
        labels = [f"{cfg['numeric'][c]['label'] if c in cfg['numeric'] else cfg['categorical'][c]['label']}"
                  f" = {values[c]}" for c in top.index]
        fig = go.Figure(go.Bar(x=top.values * 100, y=labels, orientation="h",
                               marker_color=["#d9534f" if v > 0 else "#2e9d5b" for v in top.values]))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Change in probability vs. a typical customer (percentage points)")
        show(fig)
        st.caption("🔴 pushes risk **up** · 🟢 pushes risk **down**")

    with st.expander("See the engineered features the model used"):
        show_df(X.T.rename(columns={0: "value"}).astype(str))


{"📊 Data & EDA": page_eda, "🏆 Model comparison": page_models,
 "📁 Bulk scoring": page_bulk, "🧍 Single customer": page_single}[page]()
