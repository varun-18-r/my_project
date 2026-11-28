import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import precision_score, recall_score

# Find the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load the trained model and feature names
model = joblib.load(project_folder / "ml_models" / "fraud_model.joblib")
feature_names = joblib.load(project_folder / "ml_models" / "feature_names.joblib")

# App title
st.title("Credit Card Fraud Detection")
st.write("Upload transaction records and test the fraud detection model.")

# Upload a CSV file
st.subheader("Upload Transaction Dataset")
file = st.file_uploader("Choose a CSV file", type=["csv"])

# Set the fraud threshold
st.subheader("Prediction Settings")
threshold = st.slider("Fraud Threshold", 0.0, 1.0, 0.5, 0.01)

if file is not None:

    # Read the uploaded dataset
    data = pd.read_csv(file)

    st.subheader("Uploaded Transactions")
    st.dataframe(data.head())

    # Check that the required model columns are present
    missing_columns = [
        column for column in feature_names if column not in data.columns
    ]

    if missing_columns:
        st.error("Some required columns are missing from your CSV.")
        st.write(missing_columns)

    else:
        # Select the model input columns in the correct order
        X = data[feature_names].copy()

        # Make sure the input values are numbers
        for column in feature_names:
            X[column] = pd.to_numeric(X[column], errors="coerce")

        if X.isnull().any().any():
            st.error("Some feature values are empty or not numeric. Please check your CSV.")

        else:
            # Get the probability that each transaction is fraud
            probabilities = model.predict_proba(X)[:, 1]

            # Apply the selected threshold
            predictions = (probabilities >= threshold).astype(int)

            # Add predictions to a copy of the uploaded data
            results = data.copy()
            results["Fraud Probability"] = probabilities
            results["Prediction"] = predictions

            results["Prediction"] = results["Prediction"].map({
                0: "Normal",
                1: "Fraud"
            })

            st.subheader("Prediction Results")
            st.dataframe(results)

            # Count predicted fraud and normal transactions
            fraud_count = int((predictions == 1).sum())
            normal_count = int((predictions == 0).sum())

            st.subheader("Transaction Summary")
            st.write("Total Transactions:", len(data))
            st.write("Predicted Fraud Transactions:", fraud_count)
            st.write("Predicted Normal Transactions:", normal_count)

            # Calculate precision and recall when actual labels are available
            if "Class" in data.columns:

                actual_values = pd.to_numeric(data["Class"], errors="coerce")

                if actual_values.isnull().any() or not actual_values.isin([0, 1]).all():
                    st.warning("The Class column must contain only 0 (normal) and 1 (fraud).")

                else:
                    precision = precision_score(
                        actual_values, predictions, zero_division=0
                    )

                    recall = recall_score(
                        actual_values, predictions, zero_division=0
                    )

                    st.subheader("Model Performance")

                    col1, col2 = st.columns(2)
                    col1.metric("Precision", f"{precision:.3f}")
                    col2.metric("Recall", f"{recall:.3f}")

            else:
                st.info(
                    "Precision and recall need actual labels. "
                    "Include a Class column in your CSV: 0 = normal, 1 = fraud."
                )

else:
    st.info("Upload a CSV file to start testing transactions.")
