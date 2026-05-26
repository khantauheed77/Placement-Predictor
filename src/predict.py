from pathlib import Path
import sys

import joblib
import pandas as pd


# --- Path Configuration ---
BASE_DIR = Path(__file__).resolve().parents[1]   # Project root
SRC_DIR = BASE_DIR / "src"
MODEL_PATH = BASE_DIR / "models" / "placement_model.pkl"    # Trained model
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"    # Expected input columns

# Add src/ to path so preprocessing.py (used inside the model pipeline) can be imported
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))


def cap_probability(probability):
    # Cap the probability at 0.92 if it exceeds 0.95
    # This prevents overconfident predictions (e.g. 99% placed) which are unrealistic
    if probability > 0.95:
        return 0.92
    return probability


def predict_placement(student_profile):
    # Load the saved model pipeline and expected column order from disk
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLUMNS_PATH)

    # Convert the student profile dict into a DataFrame with the correct column order
    # The model expects input in the exact same format it was trained on
    input_df = pd.DataFrame([student_profile], columns=model_columns)

    # predict_proba returns [[prob_not_placed, prob_placed]]
    # We take index [0][1] to get the probability of being PLACED
    probability = cap_probability(float(model.predict_proba(input_df)[0][1]))

    # If probability >= 50%, predict PLACED, otherwise NOT PLACED
    result = "PLACED" if probability >= 0.5 else "NOT PLACED"

    return {
        "result": result,
        "placement_probability": round(probability * 100, 1),  # Convert to percentage
    }


# This block runs only when you execute predict.py directly (not when imported)
if __name__ == "__main__":
    # Sample student profile for testing
    sample = {
        "Age": 21,
        "Gender": "Male",
        "Degree": "B.Tech",
        "Branch": "CSE",
        "CGPA": 8.5,
        "Internships": 1,
        "Projects": 2,
        "Coding_Skills": 7,
        "Communication_Skills": 7,
        "Aptitude_Test_Score": 70,
        "Soft_Skills_Rating": 7,
        "Certifications": 1,
        "Backlogs": 0,
    }
    print(predict_placement(sample))
