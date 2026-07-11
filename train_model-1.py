"""
train_model.py
----------------
Trains the Smart Farming crop-recommendation model using the same
method as the research notebook (analysis.ipynb):

  1. Load Smart_Farming_Realistic_1020.xlsx
  2. Clean: mean-impute numeric columns, mode-impute categorical
     columns, drop duplicate rows
  3. Encode Crop and Fertilizer with LabelEncoder
  4. Train/test split (80/20, stratified, random_state=42)
  5. Train a RandomForestClassifier(n_estimators=200, random_state=42)
     to predict Crop from the 7 soil/climate features
  6. Evaluate accuracy, classification report, confusion matrix
  7. Build a Crop -> Fertilizer lookup table (most common fertilizer
     per crop, same logic the notebook uses at prediction time) so the
     deployed app can recommend both a crop AND a fertilizer
  8. Export everything needed for deployment to crop_model.pkl

Run:
    python train_model.py
"""

import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = "Smart_Farming_Realistic_1020.xlsx"
MODEL_PATH = "crop_model.pkl"

FEATURE_COLUMNS = ["Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"]
RANDOM_STATE = 42


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Load the Excel dataset and clean it exactly as the research notebook does."""
    try:
        df = pd.read_excel(path)
    except FileNotFoundError:
        print(f"ERROR: Could not find '{path}'. Make sure the Excel file is in this folder.")
        sys.exit(1)

    required_columns = FEATURE_COLUMNS + ["Crop", "Fertilizer"]
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        print(f"ERROR: Dataset is missing required column(s): {missing}")
        sys.exit(1)

    print("Dataset Loaded Successfully.")
    print(f"Raw shape: {df.shape}")

    print("\nMissing Values Before Cleaning")
    print(df.isnull().sum())

    # Mean-impute numeric columns
    numeric_columns = df.select_dtypes(include=np.number).columns
    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].mean())

    # Mode-impute categorical columns
    categorical_columns = df.select_dtypes(include=["object", "string"]).columns
    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    print("\nMissing Values After Cleaning")
    print(df.isnull().sum())

    dupes_before = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\nDuplicate rows removed: {dupes_before}")
    print(f"Clean shape: {df.shape}")

    return df


def main():
    print("=" * 60)
    print("SMART FARMING PROJECT — MODEL TRAINING")
    print("=" * 60)

    # 1-2. Load + clean
    df = load_and_clean_data(DATA_PATH)

    print("\nCrop Distribution")
    print(df["Crop"].value_counts())
    print("\nFertilizer Distribution")
    print(df["Fertilizer"].value_counts())

    # 3. Encode Crop and Fertilizer
    crop_encoder = LabelEncoder()
    fertilizer_encoder = LabelEncoder()

    df["Crop_Encoded"] = crop_encoder.fit_transform(df["Crop"])
    df["Fertilizer_Encoded"] = fertilizer_encoder.fit_transform(df["Fertilizer"])

    # Build the Crop -> Fertilizer lookup (most common fertilizer per crop),
    # same logic the notebook applies at prediction time
    fertilizer_lookup = (
        df.groupby("Crop_Encoded")["Fertilizer_Encoded"]
        .agg(lambda x: x.mode()[0])
        .to_dict()
    )

    # 4. Features / target
    X = df[FEATURE_COLUMNS]
    y = df["Crop_Encoded"]

    print(f"\nFeatures Shape : {X.shape}")
    print(f"Target Shape : {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTraining Samples : {len(X_train)}")
    print(f"Testing Samples : {len(X_test)}")

    # 5. Train Random Forest
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    print("\nModel Training Completed.")

    # 6. Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\nModel Accuracy")
    print(f"{accuracy * 100:.2f}%")

    print("\nClassification Report")
    print(classification_report(y_test, predictions, target_names=crop_encoder.classes_, zero_division=0))

    print("\nConfusion Matrix")
    print(pd.DataFrame(
        confusion_matrix(y_test, predictions),
        index=crop_encoder.classes_,
        columns=crop_encoder.classes_,
    ))

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nFeature Importances:")
    for feat, score in importances.items():
        print(f"  {feat:<12}: {score:.4f}")

    # 7-8. Export full bundle for deployment
    model_bundle = {
        "model": model,
        "crop_encoder": crop_encoder,
        "fertilizer_encoder": fertilizer_encoder,
        "fertilizer_lookup": fertilizer_lookup,  # {crop_encoded: fertilizer_encoded}
        "feature_columns": FEATURE_COLUMNS,
        "accuracy": accuracy,
    }
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"\nModel bundle successfully saved to '{MODEL_PATH}'.")
    print("You can now run the Streamlit app with: streamlit run app.py")


if __name__ == "__main__":
    main()
