from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import FeatureEngineer


# --- Path Configuration ---
# BASE_DIR points to the project root (one level above src/)
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "train.csv"          # Input training data
MODEL_PATH = BASE_DIR / "models" / "placement_model.pkl"   # Where trained model is saved
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"   # Where feature column names are saved
REPORT_PATH = BASE_DIR / "models" / "training_report.txt"  # Where training report is saved
TARGET_COLUMN = "Placement_Status"  # The column we are trying to predict

# These columns directly reveal the answer (e.g. "Salary" means student was placed).
# Including them would make the model cheat — so we remove them before training.
DIRECT_LEAKAGE_COLUMNS = {
    "Salary",
    "Package",
    "Placement_Offer",
    "Offer_Letter",
    "Interview_Result",
    "Company_Placed",
    "PlacementStatus",
}


def load_training_data():
    # Load CSV and strip any accidental spaces from column names
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    original_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())

    # Remove duplicate rows to avoid biasing the model
    df = df.drop_duplicates().reset_index(drop=True)

    dropped_columns = []

    # Drop Student_ID — it's just an identifier, not a useful feature
    if "Student_ID" in df.columns:
        dropped_columns.append("Student_ID")
        df = df.drop(columns=["Student_ID"])

    # Drop any data leakage columns that exist in this dataset
    leakage_columns = sorted((DIRECT_LEAKAGE_COLUMNS & set(df.columns)) - {TARGET_COLUMN})
    if leakage_columns:
        dropped_columns.extend(leakage_columns)
        df = df.drop(columns=leakage_columns)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing required target column: {TARGET_COLUMN}")

    # Convert target column text → numbers: "Placed" = 1, "Not Placed" = 0
    y = df[TARGET_COLUMN].map({"Placed": 1, "Not Placed": 0})
    if y.isna().any():
        bad_values = sorted(df.loc[y.isna(), TARGET_COLUMN].dropna().unique().tolist())
        raise ValueError(f"Unexpected target values in {TARGET_COLUMN}: {bad_values}")

    # X = input features, y = target label
    X = df.drop(columns=[TARGET_COLUMN])

    # Collect stats for the training report
    diagnostics = {
        "original_rows": original_rows,
        "rows_after_dedup": len(df),
        "duplicate_rows_removed": duplicate_rows,
        "dropped_columns": dropped_columns,
        "class_counts": y.value_counts().sort_index().to_dict(),
    }
    return X, y, diagnostics


def build_pipeline():
    # Columns that contain text — will be one-hot encoded (converted to 0/1 columns)
    categorical_features = ["Gender", "Degree", "Branch"]

    # Columns that contain numbers — will be scaled to have mean=0, std=1
    numeric_features = [
        "Age",
        "CGPA",
        "Internships",
        "Projects",
        "Coding_Skills",
        "Communication_Skills",
        "Aptitude_Test_Score",
        "Soft_Skills_Rating",
        "Certifications",
        "Backlogs",
        # These 3 are created by FeatureEngineer (derived features)
        "Skill_Score",
        "Experience_Score",
        "Academic_Strength",
    ]

    # ColumnTransformer applies different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),          # Scale numbers
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),  # Encode text
        ]
    )

    # Logistic Regression: a simple but effective binary classification algorithm
    # C=1.0 → regularization strength (higher = less regularization)
    # class_weight="balanced" → handles imbalanced classes (more "Not Placed" than "Placed")
    # max_iter=2000 → max iterations for the solver to converge
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )

    # Pipeline chains all steps: feature engineering → preprocessing → model
    # When you call pipeline.fit(), all steps run in order automatically
    return Pipeline(
        steps=[
            ("features", FeatureEngineer()),    # Step 1: Create derived features
            ("preprocess", preprocessor),        # Step 2: Scale + encode
            ("model", model),                    # Step 3: Train Logistic Regression
        ]
    )


def top_model_weights(model):
    # Extract the trained Logistic Regression from the pipeline
    classifier = model.named_steps["model"]

    # Get feature names after preprocessing (includes one-hot encoded column names)
    feature_names = model.named_steps["preprocess"].get_feature_names_out()

    # Coefficients tell us how much each feature influences the prediction
    # Positive = increases placement chance, Negative = decreases it
    coefficients = classifier.coef_[0]

    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": coefficients,
                "absolute_weight": abs(coefficients),  # Sort by importance regardless of direction
            }
        )
        .sort_values("absolute_weight", ascending=False)
        .head(15)  # Show only top 15 most influential features
    )


# --- Main Training Script ---

# Load and clean the data
X, y, diagnostics = load_training_data()

# Split into training (80%) and testing (20%) sets
# stratify=y ensures both splits have the same class ratio
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Build the full pipeline
model = build_pipeline()

# Cross-validation: train on 5 different splits of training data to check consistency
# This helps detect overfitting before final evaluation
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1", n_jobs=1)

# Final training on the full training set
model.fit(X_train, y_train)

# Predict on the test set (data the model has never seen)
y_pred = model.predict(X_test)

# --- Evaluation Metrics ---
train_accuracy = model.score(X_train, y_train)
test_accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)   # Of all predicted "Placed", how many were correct?
recall = recall_score(y_test, y_pred)          # Of all actual "Placed", how many did we catch?
f1 = f1_score(y_test, y_pred)                  # Harmonic mean of precision and recall
report = classification_report(y_test, y_pred, target_names=["Not Placed", "Placed"])
matrix = confusion_matrix(y_test, y_pred)      # Shows true/false positives and negatives
model_weights = top_model_weights(model)

# Check if train vs test accuracy gap is suspiciously small (possible data leakage warning)
gap = train_accuracy - test_accuracy
cv_scores_display = [round(float(score), 4) for score in cv_scores]
warning = ""
if test_accuracy > 0.95 and abs(gap) < 0.02:
    warning = (
        "\nWarning:\n"
        "The model still scores unusually high even with split-safe preprocessing "
        "and a smooth regularized estimator. This usually means the dataset target "
        "is synthetic, rule-generated, or too easy. Validate with real placement data "
        "before presenting this as real-world accuracy.\n"
    )

# Build the training report text
summary = f"""Data diagnostics:
Original rows: {diagnostics["original_rows"]}
Rows after deduplication: {diagnostics["rows_after_dedup"]}
Duplicate rows removed: {diagnostics["duplicate_rows_removed"]}
Dropped leakage/id columns: {diagnostics["dropped_columns"] or "None"}
Class counts: {diagnostics["class_counts"]}

Model:
LogisticRegression(
    C=1.0,
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

Cross-validation:
5-fold train F1 scores: {cv_scores_display}
Mean CV F1: {cv_scores.mean():.4f}
Std CV F1: {cv_scores.std():.4f}

Train vs test:
Train accuracy: {train_accuracy:.4f}
Test accuracy: {test_accuracy:.4f}
Accuracy gap: {gap:.4f}

Test metrics:
Accuracy: {test_accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1-score: {f1:.4f}

Confusion matrix:
{matrix} 

Classification report:
{report}

Top model weights:
{model_weights.to_string(index=False)}
{warning}"""

print(summary)

# --- Save Artifacts ---
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)                          # Save the trained pipeline
joblib.dump(X.columns.tolist(), COLUMNS_PATH)           # Save column names for inference
REPORT_PATH.write_text(summary, encoding="utf-8")       # Save the training report

print(f"\nModel saved to {MODEL_PATH}")
print(f"Training report saved to {REPORT_PATH}")
