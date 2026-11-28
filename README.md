# Titanic Survival Predictor (Streamlit)

A small interactive web app that estimates a passenger's chance of surviving the Titanic from their ticket class, sex, age and fare.

**Live app:** _paste your Streamlit Community Cloud link here_

## How it works
- A scikit-learn `DecisionTreeClassifier(max_depth=4)` was trained on the Titanic passenger list (rows with missing age dropped) and saved with `joblib`.
- `app.py` loads the model once (`@st.cache_resource`), builds a one-row DataFrame in the training column order and shows `predict_proba` with `st.metric`.
- Inputs are limited to sensible ranges, and missing-file or invalid-input cases show friendly messages.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` - the Streamlit interface
- `model.joblib` - the saved model bundle (model, feature order, test accuracy)
- `requirements.txt` - packages (scikit-learn pinned to the training version)

## Limitations
Educational example only. It learned from one historical dataset with few features, so it cannot describe real-world risk and is not advice.
