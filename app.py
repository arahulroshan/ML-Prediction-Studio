
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="ML Prediction Studio",
    page_icon="⚡",
    layout="wide"
)

# Neon Blue and Black Theme
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top right,
    #071b3d, #030712 55%, #000000);
    color: #e0f2fe;
}

h1, h2, h3 {
    color: #38bdf8 !important;
    text-shadow: 0 0 12px #0284c7;
}

.stButton button {
    background: linear-gradient(90deg, #0284c7, #2563eb);
    color: white;
    border: 1px solid #38bdf8;
    border-radius: 12px;
    font-weight: bold;
    box-shadow: 0 0 15px #0284c766;
}

div[data-testid="stMetric"] {
    background: #071a35;
    border: 1px solid #0284c7;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

try:
    bundle = load_model()
    model = bundle["model"]
except FileNotFoundError:
    st.error("Model not found! Run train_model.py first.")
    st.stop()

# Header
st.title("⚡ ML Prediction Studio")
st.subheader("Student Performance Prediction System")

st.write(
    "Predict student examination performance "
    "using Machine Learning."
)

st.divider()

st.header("📊 Student Information")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider(
        "Daily Study Hours", 1.0, 10.0, 5.0
    )

    attendance = st.slider(
        "Attendance Percentage", 40, 100, 80
    )

    previous_marks = st.slider(
        "Previous Exam Marks", 30, 100, 70
    )

with col2:
    assignment_score = st.slider(
        "Assignment Score", 30, 100, 75
    )

    sleep_hours = st.slider(
        "Daily Sleep Hours", 4.0, 10.0, 7.0
    )

st.divider()

if st.button(
    "🚀 Predict Student Performance",
    use_container_width=True
):

    input_data = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "assignment_score": assignment_score,
        "sleep_hours": sleep_hours
    }])

    prediction = model.predict(input_data)[0]
    prediction = max(0, min(100, prediction))

    st.header("✨ Prediction Results")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Predicted Exam Score",
            f"{prediction:.2f}/100"
        )

    with c2:
        if prediction >= 75:
            level = "Excellent 🏆"
        elif prediction >= 60:
            level = "Good 🌟"
        elif prediction >= 40:
            level = "Average 📘"
        else:
            level = "Needs Improvement 📈"

        st.metric("Performance Level", level)

    st.progress(int(prediction))

    st.success(
        f"Predicted score: {prediction:.2f}%"
    )

    st.caption(
        "Demo prediction based on synthetic training data."
    )

st.divider()

st.header("🤖 Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Algorithm", "Random Forest")
c2.metric("MAE", f"{bundle['mae']:.2f}")
c3.metric("R² Score", f"{bundle['r2']:.3f}")

st.caption("Built with Python | Scikit-learn | Streamlit | Joblib")



# Load external CSS
def load_css():
    with open("style.css", "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css()
