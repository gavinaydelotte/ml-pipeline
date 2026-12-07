import time

import pandas as pd

# ---------------- scikit-learn ----------------
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier   # <- swap for your best model

TARGET = "loan"
# borrower attributes only; campaign/contact columns aren't relevant to a loan predictor
FEATURES = ["age", "job", "marital", "education", "default", "balance", "housing"]

df = pd.read_csv("data/bank-full.csv", sep=";")

t1 = time.perf_counter()

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),   # match PyCaret's params
])

model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, "model.joblib")

sklearn_time = time.perf_counter() - t1
print(f"scikit-learn section took {sklearn_time:.1f} s")
