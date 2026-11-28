"""Titanic survival predictor - a small Streamlit app around a decision tree.

Educational example only. The model learned from the historical Titanic passenger
list and says nothing about real-world risk or advice.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

MODEL_PATH = "model.joblib"
DEFAULT_FEATURES = ["pclass", "sex", "age", "fare"]   # must match the training order
CLASS_LABELS = {1: "1st class", 2: "2nd class", 3: "3rd class"}


@st.cache_resource
def load_bundle(path: str = MODEL_PATH) -> dict:
    """Load the saved model once and reuse it on every interaction."""
    obj = joblib.load(path)
    if isinstance(obj, dict):                       # bundle saved by the notebook
        return obj
    return {"model": obj, "features": DEFAULT_FEATURES}   # a bare model file


def check_inputs(pclass, age, fare):
    """Return (errors, warnings) for the values chosen in the form."""
    errors, warnings = [], []
    if pclass not in CLASS_LABELS:
        errors.append("Please choose a ticket class.")
    if age is None or not (0 < age <= 100):
        errors.append("Age must be between 1 and 100.")
    if fare is None or fare < 0:
        errors.append("Fare cannot be negative.")
    if not errors and pclass == 3 and fare > 100:
        warnings.append("A 3rd-class ticket with a very high fare is an unusual combination, "
                        "so the model may be less reliable here.")
    return errors, warnings


st.title("🚢 Would this passenger have survived?")
st.write("Choose a passenger's details and the model will estimate their chance of survival "
         "based on the Titanic passenger list.")

with st.sidebar:
    st.header("About this model")
    st.write("A decision tree (scikit-learn) trained on Titanic passengers with known age and fare.")
    try:
        info = load_bundle()
        if "test_accuracy" in info:
            st.write(f"Accuracy on unseen test passengers: **{info['test_accuracy']:.0%}**")
        if "train_rows" in info:
            st.write(f"Trained on **{info['train_rows']}** passengers.")
    except Exception:
        st.write("Model details are not available right now.")
    st.caption("Educational example. It describes a historical dataset and is not advice.")

col_a, col_b = st.columns(2)
with col_a:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2, format_func=lambda c: CLASS_LABELS[c])
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
with col_b:
    age = st.slider("Age (years)", 1, 80, 30)
    fare = st.slider("Fare paid", 0, 500, 30)

if st.button("Predict", type="primary"):
    errors, warnings = check_inputs(pclass, age, fare)
    if errors:
        for message in errors:
            st.error(message)
        st.stop()
    for message in warnings:
        st.warning(message)

    try:
        bundle = load_bundle()
    except FileNotFoundError:
        st.error("The model file (model.joblib) is missing. Run the training notebook and save it first.")
        st.stop()
    except Exception:
        st.error("The model file could not be loaded. It may have been saved with a different "
                 "scikit-learn version, so please retrain and save it again.")
        st.stop()

    model, features = bundle["model"], bundle["features"]
    values = {"pclass": pclass, "sex": 1 if sex == "female" else 0, "age": age, "fare": fare}
    row = pd.DataFrame([[values[name] for name in features]], columns=features)

    try:
        survived_col = list(model.classes_).index(1)
        chance = float(model.predict_proba(row)[0][survived_col])
    except Exception:
        st.error("Something went wrong while making the prediction. Please try different inputs.")
        st.stop()

    left, right = st.columns([1, 2])
    with left:
        st.metric("Estimated chance of survival", f"{chance:.0%}")
    with right:
        st.progress(chance)
        if chance >= 0.5:
            st.success("The model leans towards **survived**.")
        else:
            st.info("The model leans towards **did not survive**.")

    with st.expander("What the model saw"):
        st.dataframe(row, hide_index=True)

    st.caption("A learning exercise based on one historical dataset. It is not advice and "
               "it cannot say what would happen to any real person.")
