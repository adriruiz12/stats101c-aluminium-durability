import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, log_loss, roc_auc_score, accuracy_score

# =========================
# 1. Locate script folder and CSVs
# =========================
HERE = Path(__file__).resolve().parent
print("Script directory:", HERE)
print("Files in directory:", os.listdir(HERE))

# These filenames must match exactly what you have
train_path = HERE / "aluminum_coldRoll_train.csv"
test_path  = HERE / "aluminum_coldRoll_testNoY.csv"

print("Train path:", train_path)
print("Test path :", test_path)

# Read the CSVs using full paths
train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

# =========================
# 2. Define features (X) and target (y)
# =========================
X = train.drop(columns=["y_passXtremeDurability"])
y = train["y_passXtremeDurability"]

# Categorical and numerical columns (from the codebook / dtypes)
cat_cols = [
    "alloy",
    "cutTemp",
    "rollTemp",
    "topEdgeMicroChipping",
    "blockSource",
    "machineRestart",
]

num_cols = [
    "firstPassRollPressure",
    "secondPassRollPressure",
    "contourDefNdx",
    "clearPassNdx",
]

# =========================
# 3. Train / validation split
# =========================
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,  # preserve class balance
)

# =========================
# 4. Preprocessing + logistic regression model
# =========================
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ],
    remainder="drop",
)

logreg = LogisticRegression(max_iter=1000)

model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", logreg),
])

# =========================
# 5. Train on training split
# =========================
model.fit(X_train, y_train)

# =========================
# 6. Performance on validation set
# =========================
# Probabilities for class 1
proba_valid = model.predict_proba(X_valid)[:, 1]
# Hard 0/1 predictions with threshold 0.5
pred_valid = (proba_valid >= 0.5).astype(int)

# ---- MAIN REQUESTED METRIC: MSE ----
mse = mean_squared_error(y_valid, proba_valid)

# Additional useful metrics
ll  = log_loss(y_valid, proba_valid)
auc = roc_auc_score(y_valid, proba_valid)
acc = accuracy_score(y_valid, pred_valid)

print("\n=== Validation performance ===")
print(f"MSE (probabilities vs 0/1 labels): {mse:.4f}")
print(f"Log-loss:                         {ll:.4f}")
print(f"AUC:                               {auc:.4f}")
print(f"Accuracy (threshold 0.5):          {acc:.4f}")

# =========================
# 7. Retrain on full training data and create submission for Kaggle
# =========================
model_full = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000)),
])

model_full.fit(X, y)

proba_test = model_full.predict_proba(test)[:, 1]

submission = pd.DataFrame({
    "ID": test["ID"],
    "y_passXtremeDurability": proba_test,
})

out_path = HERE / "submission_logit.csv"
submission.to_csv(out_path, index=False)

print("\nSubmission file saved as:", out_path)
print("First rows of submission:")
print(submission.head())