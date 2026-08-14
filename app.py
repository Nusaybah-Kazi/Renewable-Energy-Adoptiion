"""
Renewable Energy Adoption Predictor
------------------------------------
Streamlit frontend for the Best_Renewable_Energy_Adoption_model.pkl
(a GridSearchCV-tuned DecisionTreeClassifier).

Run locally with:
    streamlit run app.py

Deploy on Streamlit Community Cloud by pushing this repo (with the .pkl
files and requirements.txt) to GitHub and pointing Streamlit Cloud at it.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Renewable Energy Adoption Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main {
            background-color: #0f1b13;
        }
        h1, h2, h3 {
            color: #e8f5e9;
        }
        .stMetric {
            background-color: #16261a;
            border: 1px solid #2e4a34;
            border-radius: 12px;
            padding: 10px;
        }
        div[data-testid="stMetricValue"] {
            color: #6fcf97;
        }
        .prediction-box {
            padding: 1.5rem;
            border-radius: 16px;
            text-align: center;
            font-size: 1.4rem;
            font-weight: 700;
            margin-top: 1rem;
        }
        .adopt {
            background: linear-gradient(135deg, #1e5631, #43a047);
            color: white;
        }
        .no-adopt {
            background: linear-gradient(135deg, #5c1a1a, #b71c1c);
            color: white;
        }
        .caption-box {
            color: #b0bfb5;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Load model + scaler (cached so it only happens once per session)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("Best_Renewable_Energy_Adoption_model.pkl")
    try:
        scaler = joblib.load("scaler.pkl")
    except FileNotFoundError:
        scaler = None
    return model, scaler


try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error(
        "Couldn't find `Best_Renewable_Energy_Adoption_model.pkl`. "
        "Place it in the same folder as this app.py before running."
    )
    st.stop()

if scaler is None:
    st.warning(
        "⚠️ `scaler.pkl` was not found. The model was trained on "
        "**standardized** features, so predictions below are being made "
        "on raw, unscaled input and may be inaccurate. Save your "
        "`StandardScaler` with `joblib.dump(scaler, 'scaler.pkl')` in the "
        "notebook and add it to this folder for correct results.",
        icon="⚠️",
    )

FEATURES = ["carbon_emissions", "energy_output", "renewability_index", "cost_efficiency"]

# Defaults / ranges pulled from the training data's descriptive stats
FEATURE_INFO = {
    "carbon_emissions": {
        "label": "Carbon Emissions",
        "help": "Estimated carbon emissions associated with the energy source.",
        "min": 0.0, "max": 500.0, "default": 214.6, "step": 1.0, "unit": "units",
    },
    "energy_output": {
        "label": "Energy Output",
        "help": "Total energy output produced.",
        "min": 0.0, "max": 1200.0, "default": 548.0, "step": 1.0, "unit": "units",
    },
    "renewability_index": {
        "label": "Renewability Index",
        "help": "Score from 0 (non-renewable) to 1 (fully renewable).",
        "min": 0.0, "max": 1.0, "default": 0.52, "step": 0.01, "unit": "",
    },
    "cost_efficiency": {
        "label": "Cost Efficiency",
        "help": "Cost-efficiency score of the energy solution.",
        "min": 0.0, "max": 6.0, "default": 2.71, "step": 0.01, "unit": "",
    },
}

# --------------------------------------------------------------------------
# Sidebar — inputs
# --------------------------------------------------------------------------
st.sidebar.title("🌍 Input Parameters")
st.sidebar.caption("Adjust the sliders to describe an energy scenario.")

user_input = {}
for feat in FEATURES:
    info = FEATURE_INFO[feat]
    user_input[feat] = st.sidebar.slider(
        info["label"],
        min_value=info["min"],
        max_value=info["max"],
        value=info["default"],
        step=info["step"],
        help=info["help"],
    )

st.sidebar.markdown("---")
predict_clicked = st.sidebar.button("🔮 Predict Adoption", use_container_width=True)

# --------------------------------------------------------------------------
# Main layout
# --------------------------------------------------------------------------
st.title("🌱 Renewable Energy Adoption Predictor")
st.markdown(
    "<span class='caption-box'>Powered by a hyperparameter-tuned "
    "Decision Tree Classifier — predicts whether a given energy scenario "
    "is likely to see renewable adoption.</span>",
    unsafe_allow_html=True,
)
st.markdown("")

col_left, col_right = st.columns([1, 1.2])

with col_left:
    st.subheader("Scenario Summary")
    input_df = pd.DataFrame([user_input])
    st.dataframe(
        input_df.rename(columns={k: v["label"] for k, v in FEATURE_INFO.items()}),
        use_container_width=True,
        hide_index=True,
    )

    m1, m2 = st.columns(2)
    m1.metric("Renewability Index", f"{user_input['renewability_index']:.2f}")
    m2.metric("Cost Efficiency", f"{user_input['cost_efficiency']:.2f}")
    m3, m4 = st.columns(2)
    m3.metric("Carbon Emissions", f"{user_input['carbon_emissions']:.1f}")
    m4.metric("Energy Output", f"{user_input['energy_output']:.1f}")

with col_right:
    st.subheader("Prediction")

    if predict_clicked:
        X_new = pd.DataFrame([user_input])[FEATURES]

        if scaler is not None:
            X_transformed = scaler.transform(X_new)
        else:
            X_transformed = X_new.values

        prediction = model.predict(X_transformed)[0]
        proba = (
            model.predict_proba(X_transformed)[0]
            if hasattr(model, "predict_proba")
            else None
        )

        if prediction == 1:
            st.markdown(
                "<div class='prediction-box adopt'>✅ Likely ADOPTION</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='prediction-box no-adopt'>❌ Likely NON-ADOPTION</div>",
                unsafe_allow_html=True,
            )

        if proba is not None:
            st.markdown("")
            prob_df = pd.DataFrame(
                {
                    "Outcome": ["Non-Adoption", "Adoption"],
                    "Probability": proba,
                }
            )
            fig, ax = plt.subplots(figsize=(5, 2.5))
            colors = ["#b71c1c", "#43a047"]
            ax.barh(prob_df["Outcome"], prob_df["Probability"], color=colors)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            for i, v in enumerate(prob_df["Probability"]):
                ax.text(v + 0.02, i, f"{v:.1%}", va="center", color="white")
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            ax.tick_params(colors="white")
            ax.xaxis.label.set_color("white")
            ax.spines[:].set_color("#4a4a4a")
            st.pyplot(fig, use_container_width=True)
    else:
        st.info("Set your parameters in the sidebar, then click **Predict Adoption**.")

st.markdown("---")

# --------------------------------------------------------------------------
# Model insight section
# --------------------------------------------------------------------------
with st.expander("🌳 About the model"):
    st.write(
        "This app uses a Decision Tree Classifier tuned via `GridSearchCV` "
        "over `max_depth`, `min_samples_split`, `min_samples_leaf`, and "
        "`criterion` (Gini / Entropy), selected by 5-fold cross-validated "
        "accuracy. It predicts whether renewable energy is likely to be "
        "**adopted (1)** or **not adopted (0)** based on four scenario "
        "features."
    )
    st.write("**Features used:**")
    for feat in FEATURES:
        st.markdown(f"- **{FEATURE_INFO[feat]['label']}** — {FEATURE_INFO[feat]['help']}")

    if hasattr(model, "feature_importances_"):
        st.write("**Feature importances:**")
        importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(
            ascending=True
        )
        fig2, ax2 = plt.subplots(figsize=(5, 2.5))
        ax2.barh(
            [FEATURE_INFO[f]["label"] for f in importances.index],
            importances.values,
            color="#43a047",
        )
        fig2.patch.set_alpha(0)
        ax2.set_facecolor("none")
        ax2.tick_params(colors="white")
        ax2.spines[:].set_color("#4a4a4a")
        st.pyplot(fig2, use_container_width=True)

st.caption("Built with Streamlit · Decision Tree model trained with scikit-learn")
