"""
feature_engineering_tabular.py
------------------------------
Tabular feature engineering and scaling utilities for the fraud-review-detector project.
"""

import string
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


class TabularFeatureBuilder:
    """
    Builds tabular features from review metadata and text-based metrics,
    and handles preprocessing / scaling of these features.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = [
            "review_length",
            "word_count",
            "avg_word_length",
            "punct_density",
            "exclamation_count",
            "question_count",
            "uppercase_ratio",
            "unique_word_ratio",
            "rating",
            "review_hour",
            "review_dayofweek"
        ]

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes the input dataframe and extracts engineered tabular features.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe containing 'reviewText', 'overall', and 'unixReviewTime'.

        Returns
        -------
        pd.DataFrame
            A new dataframe containing only the engineered tabular features.
        """
        # Ensure reviewText is string and filled
        text_series = df["reviewText"].fillna("").astype(str)

        # 1. review_length (raw character length)
        review_length = text_series.str.len()

        # 2. word_count
        # split by whitespace to count words
        words_lists = text_series.str.split()
        word_count = words_lists.str.len()

        # Helper to compute ratios and handle division by zero
        def safe_divide(numerator, denominator):
            # If denominator is 0, return 0. Otherwise divide.
            return numerator.divide(denominator).fillna(0).replace([float('inf'), float('-inf')], 0)

        # 3. avg_word_length
        # total characters / total words
        avg_word_length = safe_divide(review_length, word_count)

        # Punctuation set for density count
        punct_set = set(string.punctuation)

        def count_punctuations(text):
            return sum(1 for char in text if char in punct_set)

        # 4. punct_density
        punct_count = text_series.apply(count_punctuations)
        punct_density = safe_divide(punct_count, review_length)

        # 5. exclamation_count
        exclamation_count = text_series.str.count("!")

        # 6. question_count
        question_count = text_series.str.count(r"\?")

        # 7. uppercase_ratio
        def count_uppercase(text):
            return sum(1 for char in text if char.isupper())

        uppercase_count = text_series.apply(count_uppercase)
        uppercase_ratio = safe_divide(uppercase_count, review_length)

        # 8. unique_word_ratio
        def count_unique_words(words):
            return len(set(words))

        unique_word_count = words_lists.apply(count_unique_words)
        unique_word_ratio = safe_divide(unique_word_count, word_count)

        # 9. rating (overall)
        rating = pd.to_numeric(df["overall"], errors="coerce").fillna(3.0)

        # Datetime helpers
        # Convert unix timestamp to datetime
        datetime_series = pd.to_datetime(df["unixReviewTime"], unit="s", errors="coerce").fillna(pd.Timestamp("1970-01-01"))

        # 10. review_hour
        review_hour = datetime_series.dt.hour

        # 11. review_dayofweek
        review_dayofweek = datetime_series.dt.dayofweek

        # Construct features DataFrame
        features_df = pd.DataFrame({
            "review_length": review_length,
            "word_count": word_count,
            "avg_word_length": avg_word_length,
            "punct_density": punct_density,
            "exclamation_count": exclamation_count,
            "question_count": question_count,
            "uppercase_ratio": uppercase_ratio,
            "unique_word_ratio": unique_word_ratio,
            "rating": rating,
            "review_hour": review_hour,
            "review_dayofweek": review_dayofweek
        })

        return features_df

    def get_feature_names(self) -> list[str]:
        """Returns the list of engineered feature names."""
        return self.feature_names

    def fit_scaler(self, X) -> "TabularFeatureBuilder":
        """Fits StandardScaler on feature matrix X."""
        self.scaler.fit(X)
        return self

    def transform_scaler(self, X):
        """Transforms feature matrix X using the fitted scaler."""
        return self.scaler.transform(X)

    def fit_transform_scaler(self, X):
        """Fits and transforms feature matrix X in one step."""
        return self.scaler.fit_transform(X)

    def save_scaler(self, path: str) -> None:
        """Saves the fitted scaler using joblib to the specified path."""
        joblib.dump(self.scaler, path)
        print(f"[TabularFeatureBuilder] Scaler saved → {path}")

    def load_scaler(self, path: str) -> "TabularFeatureBuilder":
        """Loads a saved scaler from the specified path."""
        self.scaler = joblib.load(path)
        print(f"[TabularFeatureBuilder] Scaler loaded ← {path}")
        return self
