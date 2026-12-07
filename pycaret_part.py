import time

import pandas as pd
from pycaret.classification import (
    setup, compare_models, pull, predict_model, plot_model, save_model,
)

TARGET = "loan"
# borrower attributes only; campaign/contact columns aren't relevant to a loan predictor
FEATURES = ["age", "job", "marital", "education", "default", "balance", "housing"]

df = pd.read_csv("data/bank-full.csv", sep=";")

t1 = time.perf_counter()

# mirrors discovery.py: 70/30 stratified split, mean/mode imputation,
# standard scaling on numerics, one-hot on categoricals
setup(
    data=df[FEATURES + [TARGET]],
    target=TARGET,
    train_size=0.7,
    data_split_stratify=True,
    numeric_imputation="mean",
    categorical_imputation="mode",
    normalize=True,
    normalize_method="zscore",
    session_id=42,
    n_jobs=-1,
    verbose=False,
)

best = compare_models()
pull().to_csv("pycaret_leaderboard.csv")

# hold-out (30%) evaluation of the best model (displays its own metrics table)
predict_model(best)

plot_model(best, plot="confusion_matrix", save=True)   # -> "Confusion Matrix.png"
save_model(best, "pycaret_model")                      # -> pycaret_model.pkl

pycaret_time = time.perf_counter() - t1
print(f"PyCaret section took {pycaret_time:.1f} s")
