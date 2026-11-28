"""Train the Titanic survival model and save it for the Streamlit app.

Run:  python train_model.py
Creates: model.joblib (the trained model) and model_info.json (feature order + facts the app shows).
"""
import json
import joblib
import numpy as np
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FEATURES = ["pclass", "sex", "age", "fare"]          # the app must use exactly this order

# 1) Load and prepare (same steps as Project 4)
df = sns.load_dataset("titanic")[["survived", "pclass", "sex", "age", "fare"]].dropna()
df["sex"] = (df["sex"] == "female").astype(int)        # female = 1, male = 0
X, y = df[FEATURES], df["survived"]

# 2) Split, baseline, train
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
baseline_acc = accuracy_score(
    y_test, DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test))
model = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE).fit(X_train, y_train)
test_acc = accuracy_score(y_test, model.predict(X_test))

# 3) Save the model and some facts about it
joblib.dump(model, "model.joblib")

fare_by_class = {
    str(c): {"p1": float(np.percentile(g, 1)), "median": float(g.median()), "p99": float(np.percentile(g, 99))}
    for c, g in df.groupby("pclass")["fare"]
}
info = {
    "features": FEATURES,
    "training_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "test_accuracy": round(float(test_acc), 3),
    "baseline_accuracy": round(float(baseline_acc), 3),
    "fare_by_class": fare_by_class,
}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)

print(f"Saved model.joblib and model_info.json")
print(f"Test accuracy {test_acc:.3f} vs baseline {baseline_acc:.3f} ({len(X_test)} test passengers)")
