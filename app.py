import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def html(markup):
    # One line per block, so Streamlit's markdown never treats indented HTML as code
    st.markdown(re.sub(r"\n\s*", " ", markup).strip(), unsafe_allow_html=True)


# ---------------------------------------------------------------- Style
html(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

:root {
    --accent: #FFB400;
    --blue: #2F7BFF;
    --cyan: #22D3EE;
    --glass: rgba(255, 255, 255, 0.045);
    --line: rgba(255, 255, 255, 0.10);
    --muted: #A8B0BD;
}

.stApp {
    font-family: 'Outfit', sans-serif;
    color: #fff;
    background:
        radial-gradient(1100px 700px at 80% 8%, rgba(47, 123, 255, 0.22), transparent 60%),
        radial-gradient(900px 600px at 8% 92%, rgba(34, 211, 238, 0.10), transparent 60%),
        #000;
}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu {display: none;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1120px; padding-top: 2.2rem; padding-bottom: 150px; position: relative; z-index: 1;}

/* ---------- Animated background ---------- */
.bg {position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden;}
.bg::before {
    content: ""; position: absolute; inset: 0; opacity: 0.55;
    background-image: radial-gradient(rgba(255, 255, 255, 0.07) 1px, transparent 1px);
    background-size: 30px 30px;
    -webkit-mask-image: radial-gradient(ellipse at 60% 30%, #000 10%, transparent 70%);
    mask-image: radial-gradient(ellipse at 60% 30%, #000 10%, transparent 70%);
}
.bg span {position: absolute; border-radius: 50%; filter: blur(90px); opacity: 0.55;}
.bg .o1 {width: 420px; height: 420px; background: #1d4ed8; top: -80px; right: 6%; animation: drift1 16s ease-in-out infinite;}
.bg .o2 {width: 340px; height: 340px; background: #0891b2; bottom: 8%; left: -80px; animation: drift2 20s ease-in-out infinite;}
.bg .o3 {width: 220px; height: 220px; background: #b45309; top: 48%; left: 46%; opacity: 0.22; animation: drift1 24s ease-in-out infinite reverse;}

/* ---------- Keyframes ---------- */
@keyframes fadeUp {from {opacity: 0; transform: translateY(26px);} to {opacity: 1; transform: translateY(0);}}
@keyframes fadeIn {from {opacity: 0;} to {opacity: 1;}}
@keyframes drift1 {0%, 100% {transform: translate(0, 0);} 50% {transform: translate(-60px, 50px);}}
@keyframes drift2 {0%, 100% {transform: translate(0, 0);} 50% {transform: translate(70px, -40px);}}
@keyframes spin {to {transform: rotate(360deg);}}
@keyframes spinBack {to {transform: rotate(-360deg);}}
@keyframes breathe {0%, 100% {transform: scale(1);} 50% {transform: scale(1.07);}}
@keyframes floaty {0%, 100% {transform: translateY(0);} 50% {transform: translateY(-14px);}}
@keyframes pulse {0% {box-shadow: 0 0 0 0 rgba(23, 178, 106, 0.7);} 100% {box-shadow: 0 0 0 12px rgba(23, 178, 106, 0);}}
@keyframes grow {from {transform: scaleX(0);} to {transform: scaleX(1);}}
@keyframes shine {to {background-position: 200% center;}}
@keyframes popIn {0% {opacity: 0; transform: scale(0.85);} 60% {transform: scale(1.03);} 100% {opacity: 1; transform: scale(1);}}
@keyframes glow {0%, 100% {box-shadow: 0 0 22px currentColor;} 50% {box-shadow: 0 0 46px currentColor;}}

.up {animation: fadeUp 0.8s cubic-bezier(.2, .7, .2, 1) backwards; animation-delay: calc(var(--i, 0) * 0.12s);}

/* ---------- Hero ---------- */
.topbar {display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.4rem;}
.ready {display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 0.9rem;}
.ready i {width: 9px; height: 9px; border-radius: 50%; background: #17B26A; animation: pulse 1.6s infinite;}
.pill {background: var(--accent); color: #000; font-weight: 700; font-size: 0.85rem; padding: 8px 18px; border-radius: 999px;}
.hero-tag {color: var(--accent); font-weight: 600; font-size: 1.25rem; margin-top: 1.2rem;}
.hero-title {
    font-size: clamp(2.5rem, 6vw, 4.6rem); font-weight: 800; line-height: 1.05; margin: 0.3rem 0 1.4rem;
    background: linear-gradient(90deg, #fff 20%, #8fc2ff 45%, #fff 70%);
    background-size: 200% auto; -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; animation: shine 6s linear infinite;
}
.info-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 12px 28px; color: #E5E7EB; font-size: 0.95rem; max-width: 520px;}
.info-grid div {display: flex; align-items: center; gap: 10px;}
.stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 16px; margin-top: 2.2rem;}
.stat {background: var(--glass); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px; backdrop-filter: blur(10px); transition: transform 0.3s, border-color 0.3s;}
.stat:hover {transform: translateY(-6px); border-color: var(--accent);}
.stat b {display: block; font-size: 1.9rem; color: var(--accent);}
.stat span {color: var(--muted); font-size: 0.85rem;}

/* ---------- Glowing orb ---------- */
.orb {position: relative; width: min(400px, 82vw); aspect-ratio: 1; margin: 0 auto;}
.orb .core {
    position: absolute; inset: 29%; border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #d6edff, #2F7BFF 42%, #0a1a5c 78%);
    box-shadow: 0 0 60px 20px rgba(47, 123, 255, 0.55), 0 0 150px 60px rgba(34, 211, 238, 0.25);
    animation: breathe 4s ease-in-out infinite;
}
.orb .ring {position: absolute; border-radius: 50%; border: 1px solid rgba(130, 190, 255, 0.35);}
.orb .ring::after {content: ""; position: absolute; top: -5px; left: 50%; width: 10px; height: 10px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 16px var(--cyan);}
.orb .r1 {inset: 17%; animation: spin 9s linear infinite;}
.orb .r2 {inset: 6%; border-style: dashed; animation: spinBack 22s linear infinite;}
.orb .r2::after {background: var(--accent); box-shadow: 0 0 16px var(--accent); left: 14%; top: 10%;}
.orb .r3 {inset: -4%; animation: spin 32s linear infinite;}
.chip {
    position: absolute; background: rgba(20, 24, 36, 0.7); border: 1px solid var(--line); backdrop-filter: blur(10px);
    border-radius: 14px; padding: 9px 14px; font-size: 0.82rem; font-weight: 600; white-space: nowrap;
    animation: floaty 5s ease-in-out infinite;
}
.chip.c1 {top: 6%; left: -2%;}
.chip.c2 {top: 44%; right: -6%; animation-delay: 1.2s;}
.chip.c3 {bottom: 4%; left: 8%; animation-delay: 2.4s;}

/* ---------- Sections ---------- */
.sec-title {color: var(--accent); font-size: clamp(1.9rem, 4vw, 2.7rem); font-weight: 700; margin: 0 0 0.4rem;}
.sec-sub {color: #D1D5DB; max-width: 760px; line-height: 1.7; margin-bottom: 1.6rem;}
.sub-title {color: var(--accent); font-size: 1.35rem; font-weight: 600; margin: 1.8rem 0 1rem;}
.tl {border-left: 2px solid rgba(255, 180, 0, 0.55); padding-left: 22px; margin-left: 4px;}
.tl-item {position: relative; margin-bottom: 20px;}
.tl-item::before {content: ""; position: absolute; left: -29px; top: 7px; width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 12px var(--accent);}
.tl-item b {display: block; color: #fff; font-size: 1.05rem;}
.tl-item small {color: var(--accent); font-size: 0.88rem; line-height: 1.5;}

.tools {display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr)); gap: 16px; max-width: 760px;}
.tool {text-align: center; font-size: 0.82rem; color: #E5E7EB; transition: transform 0.3s;}
.tool:hover {transform: translateY(-8px) rotate(-3deg);}
.tool i {display: grid; place-items: center; width: 58px; height: 58px; margin: 0 auto 8px; border-radius: 16px; font-style: normal; font-weight: 800; color: #fff; font-size: 1.1rem; box-shadow: 0 8px 22px rgba(0, 0, 0, 0.5);}

/* ---------- Model cards ---------- */
.mgrid {display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 22px;}
.mcard {position: relative; overflow: hidden; border-radius: 20px; padding: 24px; min-height: 230px; border: 1px solid var(--line); transition: transform 0.35s, box-shadow 0.35s;}
.mcard::after {content: ""; position: absolute; inset: 0; background: linear-gradient(180deg, rgba(0, 0, 0, 0.05), rgba(0, 0, 0, 0.55)); pointer-events: none;}
.mcard:hover {transform: translateY(-10px) scale(1.02); box-shadow: 0 24px 50px rgba(0, 0, 0, 0.6);}
.mcard > * {position: relative; z-index: 1;}
.mcard .arrow {position: absolute; top: 16px; right: 18px; z-index: 1; opacity: 0.8; font-size: 1.2rem;}
.mname {font-size: 1.25rem; font-weight: 700;}
.macc {font-size: 2.6rem; font-weight: 800; margin: 0.6rem 0 0.2rem;}
.mbar {height: 7px; border-radius: 99px; background: rgba(255, 255, 255, 0.2); overflow: hidden; margin-bottom: 14px;}
.mbar i {display: block; height: 100%; background: #fff; border-radius: 99px; transform-origin: left; animation: grow 1.3s cubic-bezier(.2, .7, .2, 1) backwards; animation-delay: 0.4s;}
.mdesc {font-size: 0.88rem; color: rgba(255, 255, 255, 0.85); line-height: 1.5;}
.tag {display: inline-block; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; padding: 4px 10px; border-radius: 99px; background: var(--accent); color: #000; margin-right: 6px; margin-bottom: 8px;}
.g1 {background: linear-gradient(145deg, #3a2a10, #c98a2b);}
.g2 {background: linear-gradient(145deg, #06352a, #1e9e73);}
.g3 {background: linear-gradient(145deg, #23232b, #8a8a99);}
.g4 {background: linear-gradient(145deg, #0b1b45, #2f6bff);}
.g5 {background: linear-gradient(145deg, #2a0f3f, #9b5de5);}

/* ---------- Feature importance ---------- */
.frow {margin-bottom: 18px;}
.frow div.top {display: flex; justify-content: space-between; font-weight: 500; margin-bottom: 6px;}
.frow div.top span {color: var(--accent); font-weight: 700;}
.ftrack {height: 10px; border-radius: 99px; background: rgba(255, 255, 255, 0.08); overflow: hidden;}
.ftrack i {display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--cyan)); transform-origin: left; animation: grow 1.2s cubic-bezier(.2, .7, .2, 1) backwards; animation-delay: calc(var(--i, 0) * 0.08s + 0.2s);}
.note {background: var(--glass); border: 1px solid var(--line); border-left: 3px solid var(--accent); border-radius: 12px; padding: 14px 18px; color: #D1D5DB; margin-top: 1.4rem;}

/* ---------- Decision card ---------- */
.decision {position: relative; overflow: hidden; border: 1px solid; border-radius: 18px; padding: 34px 20px 30px; margin-top: 16px; text-align: center; animation: popIn 0.6s cubic-bezier(.2, .7, .2, 1) both, glow 3s ease-in-out infinite;}
.decision::before {content: ""; position: absolute; top: 0; left: 0; right: 0; height: 7px; background: currentColor;}
.decision.approved {background: #052E1C; border-color: #17B26A; color: #75E0A7;}
.decision.rejected {background: #3A0E0B; border-color: #F04438; color: #FDA29B;}
.decision.stale {opacity: 0.45; animation: none;}
.decision-label {font-size: 0.8rem; font-weight: 600; letter-spacing: 0.22em; color: #D0D5DD;}
.decision-value {font-size: 3.2rem; font-weight: 800; letter-spacing: 0.08em; line-height: 1.4;}
.decision-note {font-size: 0.95rem; color: #D0D5DD;}

.foot {text-align: center; color: #6B7280; font-size: 0.8rem; margin-top: 3rem;}

/* ---------- Streamlit widgets ---------- */
.st-key-formcard {background: var(--glass); border: 1px solid var(--line); border-radius: 20px; padding: 22px 24px; backdrop-filter: blur(12px); animation: fadeUp 0.8s backwards;}
.stApp label p {color: #E5E7EB; font-weight: 500;}
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {background: rgba(255, 255, 255, 0.04) !important; border-radius: 12px !important;}
div[data-baseweb="input"] {border: 1px solid var(--line) !important; transition: border-color 0.25s, box-shadow 0.25s;}
div[data-baseweb="input"]:focus-within {border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(255, 180, 0, 0.18);}
.stButton > button, button[data-testid="stBaseButton-primary"] {
    background: var(--accent); color: #000; font-weight: 700; border: 0; border-radius: 999px; padding: 0.6rem 1.8rem;
    transition: transform 0.25s, box-shadow 0.25s;
}
.stButton > button:hover, button[data-testid="stBaseButton-primary"]:hover {background: #FFC933; color: #000; transform: translateY(-3px); box-shadow: 0 10px 28px rgba(255, 180, 0, 0.35);}
.stButton > button:disabled {background: #3b3b3b; color: #888; transform: none; box-shadow: none;}

/* ---------- Floating bottom navigation ---------- */
.st-key-nav {
    position: fixed; bottom: 22px; left: 50%; transform: translateX(-50%); z-index: 1000;
    width: max-content; max-width: 94vw; background: rgba(40, 40, 44, 0.6); border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 999px; padding: 6px; backdrop-filter: blur(16px); box-shadow: 0 14px 40px rgba(0, 0, 0, 0.6);
    animation: fadeIn 0.9s 0.3s backwards;
}
.st-key-nav [role="radiogroup"] {gap: 2px; flex-wrap: nowrap;}
.st-key-nav label {margin: 0; padding: 9px 18px; border-radius: 999px; cursor: pointer; transition: background 0.3s;}
.st-key-nav label > div:first-child {display: none;}
.st-key-nav label p {margin: 0; font-size: 0.88rem; color: #E5E7EB; white-space: nowrap;}
.st-key-nav label:hover {background: rgba(255, 255, 255, 0.12);}
.st-key-nav label:has(input:checked) {background: #fff;}
.st-key-nav label:has(input:checked) p {color: #000; font-weight: 700;}

@media (max-width: 640px) {
    .st-key-nav label {padding: 8px 10px;}
    .st-key-nav label p {font-size: 0.7rem;}
    .info-grid {grid-template-columns: 1fr;}
    .chip.c2 {right: 0;}
}
</style>
<div class="bg"><span class="o1"></span><span class="o2"></span><span class="o3"></span></div>
"""
)

# ---------------------------------------------------------------- Model
DATA_PATH = Path(__file__).resolve().parent / "loan_approval_dataset.csv"


@st.cache_resource(show_spinner="Training the models...")
def train(modified_time):
    # Same steps as the notebook. The models are trained here, so the app
    # never depends on a saved model file or on a scikit-learn version
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    for col in ["education", "self_employed", "loan_status"]:
        data[col] = data[col].str.strip()
    data["education"] = data["education"].map({"Graduate": 1, "Not Graduate": 0})
    data["self_employed"] = data["self_employed"].map({"Yes": 1, "No": 0})
    data["loan_status"] = data["loan_status"].map({"Approved": 1, "Rejected": 0})

    data.loc[data["residential_assets_value"] < 0, "residential_assets_value"] = np.nan
    data["residential_assets_value"] = data["residential_assets_value"].fillna(
        data["residential_assets_value"].median())
    data = data.drop(columns=["loan_id"])

    x = data.drop("loan_status", axis=1)
    y = data["loan_status"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    dt_model = DecisionTreeClassifier(random_state=42).fit(x_train, y_train)
    rf_model = RandomForestClassifier(n_estimators=40, random_state=42).fit(x_train, y_train)
    knn_model = KNeighborsClassifier(n_neighbors=5).fit(x_train_scaled, y_train)
    lr_model = LogisticRegression(random_state=42).fit(x_train_scaled, y_train)
    svc_model = SVC(kernel="rbf", random_state=42).fit(x_train_scaled, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(DecisionTreeClassifier(random_state=42),
                                x_train, y_train, cv=cv, scoring="accuracy")
    ratio = x["loan_amount"] / x["income_annum"]
    scores = {
        "Decision Tree": accuracy_score(y_test, dt_model.predict(x_test)),
        "Random Forest": accuracy_score(y_test, rf_model.predict(x_test)),
        "KNN": accuracy_score(y_test, knn_model.predict(x_test_scaled)),
        "Logistic Regression": accuracy_score(y_test, lr_model.predict(x_test_scaled)),
        "SVC": accuracy_score(y_test, svc_model.predict(x_test_scaled)),
    }
    return {
        "model": dt_model,
        "features": list(x.columns),
        "accuracy": scores["Decision Tree"],
        "cv_accuracy": float(cv_scores.mean()),
        "min": {c: int(x[c].min()) for c in x.columns},
        "max": {c: int(x[c].max()) for c in x.columns},
        "median": {c: int(x[c].median()) for c in x.columns},
        "ratio_range": [float(ratio.min()), float(ratio.max())],
        "loan_terms": sorted(int(t) for t in x["loan_term"].unique()),
        "model_scores": scores,
    }


try:
    modified_time = DATA_PATH.stat().st_mtime
    saved = train(modified_time)
except Exception as error:
    st.error(f"Could not train the model ({error}). "
             "Make sure loan_approval_dataset.csv is next to app.py.")
    st.stop()

PRETTY = {
    "no_of_dependents": "Dependents",
    "education": "Education",
    "self_employed": "Self employed",
    "income_annum": "Annual income",
    "loan_amount": "Loan amount",
    "loan_term": "Loan term",
    "cibil_score": "CIBIL score",
    "residential_assets_value": "Residential assets",
    "commercial_assets_value": "Commercial assets",
    "luxury_assets_value": "Luxury assets",
    "bank_asset_value": "Bank assets",
}

# ---------------------------------------------------------------- Navigation
PAGES = ["Home", "About", "Models", "Insights", "Predict"]
ICONS = {"Home": "🏠", "About": "👤", "Models": "🧠", "Insights": "📊", "Predict": "🎯"}

st.session_state.setdefault("page", "Home")

# Widgets that are not drawn on the current page lose their value in Streamlit,
# so we copy the inputs back every run to keep them when the user changes page
INPUT_KEYS = [f"in_{c}" for c in saved["features"]]
for key in INPUT_KEYS:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

with st.container(key="nav"):
    st.radio(
        "Navigation",
        PAGES,
        key="page",
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda p: f"{ICONS[p]} {p}",
    )

page = st.session_state["page"]


def go(target):
    st.session_state["page"] = target


# ---------------------------------------------------------------- Pages
def home():
    depth = saved["model"].get_depth()
    leaves = saved["model"].get_n_leaves()
    left, right = st.columns([1.15, 1])

    with left:
        html(
            f"""
            <div class="topbar up">
                <div class="ready"><i></i>Model ready</div>
                <div class="pill">Accuracy {saved['accuracy']:.1%}</div>
            </div>
            <div class="hero-tag up" style="--i:1">Machine Learning Project</div>
            <div class="hero-title up" style="--i:2">Loan Approval<br>Prediction</div>
            <div class="info-grid up" style="--i:3">
                <div>🌳 Decision Tree classifier</div>
                <div>🧮 {len(saved['features'])} input features</div>
                <div>📁 loan_approval_dataset.csv</div>
                <div>🍃 {leaves} leaves, depth {depth}</div>
            </div>
            """
        )
        st.write("")
        st.button("Try the predictor  →", type="primary", on_click=go, args=("Predict",))

    with right:
        html(
            """
            <div class="orb up" style="--i:2">
                <div class="ring r3"></div>
                <div class="ring r2"></div>
                <div class="ring r1"></div>
                <div class="core"></div>
                <div class="chip c1">✔ Approved</div>
                <div class="chip c2">CIBIL score</div>
                <div class="chip c3">Loan ÷ Income</div>
            </div>
            """
        )

    html(
        f"""
        <div class="stats">
            <div class="stat up" style="--i:4"><b>{saved['accuracy']:.1%}</b><span>Test accuracy</span></div>
            <div class="stat up" style="--i:5"><b>{saved['cv_accuracy']:.1%}</b><span>5-fold CV accuracy</span></div>
            <div class="stat up" style="--i:6"><b>{depth}</b><span>Tree depth</span></div>
            <div class="stat up" style="--i:7"><b>{len(saved['features'])}</b><span>Features</span></div>
        </div>
        """
    )


def about():
    steps = [
        ("Data cleaning", "Strip spaces, drop loan_id, replace negative residential assets with the median"),
        ("Encoding", "education, self_employed and loan_status mapped to 0 / 1"),
        ("Train / test split", "80% train, 20% test, stratified, random_state = 42"),
        ("Scaling", "StandardScaler for KNN, Logistic Regression and SVC"),
        ("Models", "Decision Tree, Random Forest, KNN, Logistic Regression, SVC"),
        ("Validation", "5-fold Stratified Cross Validation and an overfitting check on the Decision Tree"),
    ]
    items = "".join(
        f'<div class="tl-item up" style="--i:{i + 2}"><b>{title}</b><small>{text}</small></div>'
        for i, (title, text) in enumerate(steps)
    )
    tools = [("Python", "Py", "#3776AB"), ("Pandas", "Pd", "#7C3AED"), ("NumPy", "Np", "#0EA5E9"),
             ("Scikit-learn", "Sk", "#F97316"), ("Seaborn", "Sn", "#14B8A6"),
             ("Streamlit", "St", "#EF4444"), ("Joblib", "Jb", "#64748B")]
    tiles = "".join(
        f'<div class="tool up" style="--i:{i + 8}"><i style="background:{color}">{short}</i>{name}</div>'
        for i, (name, short, color) in enumerate(tools)
    )
    html(
        f"""
        <div class="sec-title up">About</div>
        <div class="sec-sub up" style="--i:1">
            A bank has to decide whether to approve or reject each loan application.
            This project learns from past applications (income, loan amount, CIBIL score, assets and more)
            and predicts the decision for a new applicant with a Decision Tree.
        </div>
        <div class="sub-title up" style="--i:1">Pipeline</div>
        <div class="tl">{items}</div>
        <div class="sub-title up" style="--i:7">Tools</div>
        <div class="tools">{tiles}</div>
        """
    )


def models():
    scores = saved.get("model_scores") or {"Decision Tree": saved["accuracy"]}
    best = max(scores, key=scores.get)
    info = {
        "Decision Tree": ("g1", "If / else splits on the features. This is the model used in the app."),
        "Random Forest": ("g2", "40 decision trees that vote together."),
        "KNN": ("g3", "Compares the applicant with the 5 nearest ones (scaled data)."),
        "Logistic Regression": ("g4", "A linear model on the scaled data."),
        "SVC": ("g5", "Support Vector Classifier with an RBF kernel (scaled data)."),
    }
    cards = ""
    for i, (name, score) in enumerate(scores.items()):
        style, text = info.get(name, ("g3", ""))
        tags = ""
        if name == "Decision Tree":
            tags += '<span class="tag">USED IN APP</span>'
        if name == best:
            tags += '<span class="tag">BEST</span>'
        cards += (
            f'<div class="mcard {style} up" style="--i:{i + 1}"><span class="arrow">↗</span>'
            f'{tags}<div class="mname">{name}</div><div class="macc">{score:.2%}</div>'
            f'<div class="mbar"><i style="width:{score * 100:.1f}%"></i></div>'
            f'<div class="mdesc">{text}</div></div>'
        )
    html(
        f"""
        <div class="sec-title up">Models</div>
        <div class="sec-sub up" style="--i:1">Test accuracy of every model we trained on the same train / test split.</div>
        <div class="mgrid">{cards}</div>
        """
    )


def insights():
    importances = sorted(zip(saved["features"], saved["model"].feature_importances_),
                         key=lambda pair: pair[1], reverse=True)
    top = importances[0][1] or 1
    rows = "".join(
        f'<div class="frow up" style="--i:{i + 1}"><div class="top">{PRETTY.get(name, name)}'
        f'<span>{value:.1%}</span></div>'
        f'<div class="ftrack"><i style="--i:{i}; width:{value / top * 100:.1f}%"></i></div></div>'
        for i, (name, value) in enumerate(importances)
    )
    first, second = PRETTY[importances[0][0]], PRETTY[importances[1][0]]
    html(
        f"""
        <div class="sec-title up">Insights</div>
        <div class="sec-sub up" style="--i:1">How much each feature is used by the Decision Tree when it makes a decision.</div>
        <div style="max-width: 760px">{rows}</div>
        <div class="note up" style="--i:6">The tree relies mostly on <b>{first}</b> and <b>{second}</b>.</div>
        """
    )


def predict():
    html(
        """
        <div class="sec-title up">Predict</div>
        <div class="sec-sub up" style="--i:1">Enter the applicant's details and the Decision Tree will decide.</div>
        """
    )
    errors = []

    def number(label, column, step=1, money=False):
        # Limits and default value come from the training data
        low, high = saved["min"][column], saved["max"][column]
        key = f"in_{column}"
        st.session_state.setdefault(key, int(saved["median"][column]))
        value = st.number_input(label, step=step, key=key,
                                help=f"Allowed range: {low:,} to {high:,}")
        if money:
            st.caption(f"{value:,}")
        if not low <= value <= high:
            errors.append(label)
            st.error(f"{label} must be between {low:,} and {high:,}.")
        return value

    st.session_state.setdefault("in_education", "Graduate")
    st.session_state.setdefault("in_self_employed", "No")

    with st.container(key="formcard"):
        col1, col2 = st.columns(2)

        with col1:
            no_of_dependents = number("Number of Dependents", "no_of_dependents")
            education = st.selectbox("Education", ["Graduate", "Not Graduate"], key="in_education")
            self_employed = st.selectbox("Self Employed", ["No", "Yes"], key="in_self_employed")
            income_annum = number("Annual Income", "income_annum", 100_000, money=True)
            loan_amount = number("Loan Amount", "loan_amount", 100_000, money=True)
            loan_term = number("Loan Term (Years)", "loan_term", 2)

        with col2:
            cibil_score = number("CIBIL Score", "cibil_score")
            residential = number("Residential Assets Value", "residential_assets_value", 100_000, money=True)
            commercial = number("Commercial Assets Value", "commercial_assets_value", 100_000, money=True)
            luxury = number("Luxury Assets Value", "luxury_assets_value", 100_000, money=True)
            bank = number("Bank Assets Value", "bank_asset_value", 100_000, money=True)

    # Same encoding as the notebook, same column order as training
    values = {
        "no_of_dependents": no_of_dependents,
        "education": {"Graduate": 1, "Not Graduate": 0}[education],
        "self_employed": {"Yes": 1, "No": 0}[self_employed],
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential,
        "commercial_assets_value": commercial,
        "luxury_assets_value": luxury,
        "bank_asset_value": bank,
    }

    # True when the loan/income ratio is outside the training data: no automatic decision
    outside = False

    # Soft warnings: allowed values that the model rarely or never saw in training
    if not errors:
        ratio = loan_amount / income_annum
        low_ratio, high_ratio = saved["ratio_range"]
        outside = not low_ratio - 1e-9 <= ratio <= high_ratio + 1e-9
        if outside:
            st.warning(f"The loan amount is {ratio:.2f}x the annual income. In the "
                       f"training data this ratio is between {low_ratio:.2f}x and "
                       f"{high_ratio:.2f}x, so this application needs manual review.")
        if loan_term not in saved["loan_terms"]:
            terms = ", ".join(str(t) for t in saved["loan_terms"])
            st.warning(f"The training data only contains these loan terms (years): "
                       f"{terms}. The prediction may be less reliable.")

    st.write("")
    # The button stays disabled while any value is outside the allowed range
    # or the loan/income ratio needs manual review
    if st.button("Predict Decision", type="primary", disabled=bool(errors) or outside):
        row = pd.DataFrame([values])[saved["features"]]

        # The decision comes from the Decision Tree model only
        st.session_state["last"] = {
            "values": values,
            "model_time": modified_time,
            "approved": bool(saved["model"].predict(row)[0] == 1),
        }

    last = st.session_state.get("last")
    # Hide a result made by an older model file, or when manual review is needed
    if last and last["model_time"] == modified_time and not outside:
        if last["approved"]:
            status, result = "approved", "APPROVED"
        else:
            status, result = "rejected", "REJECTED"

        # The card stays visible but faded if the inputs changed after predicting
        stale = last["values"] != values
        html(
            f'<div class="decision {status}{" stale" if stale else ""}">'
            '<div class="decision-label">LOAN DECISION</div>'
            f'<div class="decision-value">{result}</div>'
            f'<div class="decision-note">The model predicts that this application '
            f'will be {status}.</div>'
            '</div>'
        )
        if stale:
            st.caption("The inputs changed after this prediction. "
                       "Press Predict Decision to update it.")


{"Home": home, "About": about, "Models": models, "Insights": insights, "Predict": predict}[page]()

html('<div class="foot">Loan Approval Prediction · Decision Tree · Built with Streamlit</div>')
