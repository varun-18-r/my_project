
# ==========================================
# CREDIT CARD FRAUD DETECTION
# MEMBER 2 - MACHINE LEARNING
# ==========================================

# SECTION 1: IMPORT LIBRARIES

import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)


# SECTION 2: LOAD THE DATASET

data = pd.read_csv("data/processed/creditcard_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# SECTION 3: SEPARATE INPUT AND OUTPUT

X = data.drop(columns=["Class"])
y = data["Class"]

print("Input features:", X.shape)
print("Target values:", y.shape)


# SECTION 4: SPLIT THE DATASET

# 70% training, 15% validation, 15% testing

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# SECTION 5: CREATE MACHINE LEARNING MODELS

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}


# SECTION 6: TRAIN AND COMPARE MODELS

results = {}

for name, model in models.items():

    print("\nTraining model:", name)

    model.fit(X_train, y_train)

    val_probabilities = model.predict_proba(X_val)[:, 1]

    score = average_precision_score(
        y_val,
        val_probabilities
    )

    results[name] = score

    print("Validation PR-AUC:", score)


# SECTION 7: SELECT THE BEST MODEL

best_name = max(results, key=results.get)

best_model = models[best_name]

print("\nBest model:", best_name)


# SECTION 8: TRAIN SELECTED MODEL ON TRAINING + VALIDATION DATA

X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

best_model.fit(X_train_final, y_train_final)


# SECTION 9: TEST THE MODEL

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (test_probabilities >= 0.5).astype(int)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, test_predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print("TEST PR-AUC:",
      average_precision_score(y_test, test_probabilities))

print("TEST ROC-AUC:",
      roc_auc_score(y_test, test_probabilities))


# SECTION 10: SAVE THE TRAINED MODEL

Path("models").mkdir(exist_ok=True)

joblib.dump(best_model, "models/fraud_model.joblib")

joblib.dump(
    list(X.columns),
    "models/feature_names.joblib"
)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Saved as: models/fraud_model.joblib")

