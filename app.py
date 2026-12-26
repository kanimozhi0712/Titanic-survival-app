from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Titanic Survival Predictor")
st.write("Move the inputs to see the estimate change.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.joblib is missing. Run the classifier notebook and add the file.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the package versions in requirements.txt.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 28)
fare = st.slider("Fare paid (pounds)", 0, 520, 15)

row = pd.DataFrame([[pclass, int(sex == "female"), age, fare]], columns=FEATURES)
chance = model.predict_proba(row)[0][1]

st.metric("Estimated chance of survival", f"{chance:.0%}")
st.progress(float(chance))
st.caption("Decision tree trained on Titanic passenger data (test accuracy about 78%). "
           "An educational example, not advice.")
