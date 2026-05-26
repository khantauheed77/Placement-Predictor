import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# FeatureEngineer is a custom transformer that creates new features from existing ones.
# It follows sklearn's API so it can be used inside a Pipeline just like StandardScaler etc.
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add stable derived features used by both training and inference."""

    # fit() does nothing here because we don't need to learn anything from the data.
    # It's required by sklearn's TransformerMixin interface.
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Make a copy so we don't modify the original dataframe
        df = pd.DataFrame(X).copy()

        # New feature: total skill score combining 3 skill columns
        # Higher value = stronger overall skill set
        df["Skill_Score"] = (
            df["Coding_Skills"]
            + df["Communication_Skills"]
            + df["Soft_Skills_Rating"]
        )

        # New feature: total hands-on experience
        # Combines internships and projects done by the student
        df["Experience_Score"] = df["Internships"] + df["Projects"]

        # New feature: academic strength
        # Combines CGPA and number of certifications earned
        df["Academic_Strength"] = df["CGPA"] + df["Certifications"]

        return df
