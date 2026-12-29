from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "lung_ai_model.joblib"
SUMMARY_PATH = ROOT / "reports" / "training_summary.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
CM_PATH = ROOT / "reports" / "confusion_matrix.png"

st.set_page_config(page_title="LUNG AI", page_icon="🫁", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }
    [data-testid="stMetric"] {
        background: rgba(120, 130, 150, 0.10);
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.sidebar.title("🫁 LUNG AI")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Dataset & Model", "Try a Sample"],
)
st.sidebar.caption("Educational demonstration using synthetic data.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run: python train_model.py")
    st.stop()

model = load_model()

summary = {}
if SUMMARY_PATH.exists():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

features = [
    "age",
    "gender",
    "country",
    "cancer_stage",
    "family_history",
    "smoking_status",
    "bmi",
    "cholesterol_level",
    "hypertension",
    "asthma",
    "cirrhosis",
    "other_cancer",
]

if page == "Overview":
    st.title("🫁 LUNG AI")
    st.subheader("Machine Learning-Based Lung Cancer Survival Prediction System")

    st.warning(
        "This project is an educational demonstration trained on synthetic "
        "data. It is not a medical diagnostic or prognostic tool."
    )

    col1, col2 = st.columns(2)
    col1.metric("Training Records", f"{summary.get('rows_used', 890000):,}")
    col2.metric("Input Features", len(features))

    st.markdown("### How LUNG AI Works")
    st.markdown(
        """
        1. A synthetic lung cancer dataset is loaded.
        2. The dataset is cleaned and preprocessed.
        3. Machine learning algorithms are trained.
        4. The best-performing model is selected.
        5. Sample information is passed to the trained model.
        6. The model generates a predicted dataset label.
        """
    )

    st.info(
        "The model identifies patterns in simulated data. "
        "Its predictions must not be used for real medical decisions."
    )

elif page == "Dataset & Model":
    st.title("Dataset & Model Evaluation")

    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)
        st.markdown("### Algorithm Comparison")
        st.dataframe(comparison, use_container_width=True, hide_index=True)

    if CM_PATH.exists():
        st.markdown("### Confusion Matrix")
        st.image(str(CM_PATH), use_container_width=True)

    st.markdown("### Dataset Information")
    st.write("Total original records: 890,000")
    st.write("Target column: survived")
    st.write("1 = Survived")
    st.write("0 = Not survived")
    st.write("Input features:")
    st.write(", ".join(features))

elif page == "Try a Sample":
    st.title("Try LUNG AI")
    st.warning(
        "Use fictional sample values only. Do not enter real people's "
        "health information. This is not a medical prediction."
    )
    st.write("Enter sample information below.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=110, value=50)
            gender = st.selectbox("Gender", ["Male", "Female"])

            country = st.selectbox(
                "Country",
                [
                    "Sweden", "Netherlands", "Hungary", "Belgium",
                    "Luxembourg", "Germany", "France", "Italy",
                    "Spain", "Portugal", "Poland", "Austria",
                    "Denmark", "Norway", "Finland", "Greece",
                    "Ireland", "Romania", "Bulgaria", "Croatia",
                    "Slovakia", "Slovenia", "Estonia", "Latvia",
                    "Lithuania", "Czech Republic", "Switzerland",
                ],
            )

            cancer_stage = st.selectbox(
                "Cancer Stage",
                ["Stage I", "Stage II", "Stage III", "Stage IV"],
            )
            family_history = st.selectbox("Family History", ["Yes", "No"])
            smoking_status = st.selectbox(
                "Smoking Status",
                ["Never Smoked", "Former Smoker", "Passive Smoker", "Current Smoker"],
            )

        with col2:
            bmi = st.number_input(
                "BMI", min_value=10.0, max_value=70.0, value=25.0
            )
            cholesterol_level = st.number_input(
                "Cholesterol Level", min_value=50, max_value=500, value=200
            )

            hypertension = st.selectbox(
                "Hypertension", [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            asthma = st.selectbox(
                "Asthma", [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            cirrhosis = st.selectbox(
                "Cirrhosis", [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            other_cancer = st.selectbox(
                "Other Cancer", [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )

        submitted = st.form_submit_button(
            "Run Prediction",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_data = pd.DataFrame(
            [
                {
                    "age": age,
                    "gender": gender,
                    "country": country,
                    "cancer_stage": cancer_stage,
                    "family_history": family_history,
                    "smoking_status": smoking_status,
                    "bmi": bmi,
                    "cholesterol_level": cholesterol_level,
                    "hypertension": hypertension,
                    "asthma": asthma,
                    "cirrhosis": cirrhosis,
                    "other_cancer": other_cancer,
                }
            ],
            columns=features,
        )

        prediction = model.predict(input_data)[0]
        st.markdown("### Prediction Result")

        if prediction == 1:
            st.success("Model Output: Survived (1)")
        else:
            st.warning("Model Output: Not Survived (0)")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            probability_df = pd.DataFrame(
                {
                    "Dataset Label": model.classes_,
                    "Model Score": probabilities,
                }
            )
            st.markdown("### Model Scores")
            st.bar_chart(probability_df.set_index("Dataset Label"))
            st.caption(
                "These scores describe the model's classification output "
                "on synthetic data. They are not real-world survival probabilities."
            )

st.markdown("---")
st.caption(
    "LUNG AI | Class 12 Artificial Intelligence Project | Educational Use Only"
)
