"""
fusion_model.py
---------------
Ensemble / fusion model that combines NLP (TF-IDF) and Tabular (XGBoost) predictions
for the fraud-review-detector project.

Fusion strategies supported:
  - 'weighted' : weighted average of probabilities
  - 'average'  : simple (equal) average of probabilities
  - 'meta'     : Logistic Regression meta-classifier trained on stacked probabilities
"""

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression

from src.text_preprocessing import TextPreprocessor
from src.feature_engineering_tabular import TabularFeatureBuilder


class FusionModel:
    """
    Combines an NLP model (trained on TF-IDF text features) and a Tabular model
    (trained on engineered metadata features) using configurable fusion strategies.

    Parameters
    ----------
    nlp_model : sklearn-compatible estimator
        Fitted model that accepts TF-IDF sparse matrices.
    tabular_model : sklearn-compatible estimator
        Fitted model that accepts scaled tabular feature matrices.
    tfidf_vectoriser : TfidfVectorizer
        Fitted TF-IDF vectoriser used to transform cleaned text.
    tabular_scaler : sklearn scaler
        Fitted scaler used to transform tabular features.
    method : str, optional
        Fusion strategy: 'weighted', 'average', or 'meta'. Default is 'weighted'.
    """

    def __init__(
        self,
        nlp_model,
        tabular_model,
        tfidf_vectoriser,
        tabular_scaler,
        method: str = "weighted",
    ):
        self.nlp_model = nlp_model
        self.tabular_model = tabular_model
        self.tfidf_vectoriser = tfidf_vectoriser
        self.tabular_scaler = tabular_scaler
        self.method = method

        self._text_preprocessor = TextPreprocessor()
        self._tabular_builder = TabularFeatureBuilder()
        # Inject the pre-fitted scaler directly into builder's attribute
        self._tabular_builder.scaler = tabular_scaler

        # Meta-classifier — populated by fit_meta()
        self.meta_clf = None

    # ------------------------------------------------------------------
    # Internal probability helpers
    # ------------------------------------------------------------------

    def get_nlp_proba(self, text_series) -> np.ndarray:
        """
        Preprocess raw text, transform via TF-IDF, return P(fraud) from nlp_model.

        Parameters
        ----------
        text_series : pd.Series
            Raw review text strings.

        Returns
        -------
        np.ndarray
            1-D array of P(fraud=1) probabilities, one per review.
        """
        cleaned = self._text_preprocessor.preprocess_series(text_series)
        X_tfidf = self.tfidf_vectoriser.transform(cleaned)
        return self.nlp_model.predict_proba(X_tfidf)[:, 1]

    def get_tabular_proba(self, df) -> np.ndarray:
        """
        Build tabular features from df, scale them, return P(fraud) from tabular_model.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe — must contain all columns needed by TabularFeatureBuilder.

        Returns
        -------
        np.ndarray
            1-D array of P(fraud=1) probabilities, one per review.
        """
        features_df = self._tabular_builder.build_features(df)
        X_scaled = self._tabular_builder.transform_scaler(features_df.values)
        return self.tabular_model.predict_proba(X_scaled)[:, 1]

    # ------------------------------------------------------------------
    # Weighted / average fusion
    # ------------------------------------------------------------------

    def predict_proba_fusion(
        self,
        df,
        text_col: str = "reviewText",
        nlp_weight: float = 0.5,
        tabular_weight: float = 0.5,
    ) -> np.ndarray:
        """
        Combine NLP and Tabular probabilities according to the chosen fusion method.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        text_col : str
            Name of the column containing raw review text.
        nlp_weight : float
            Weight given to NLP model probability. Used when method == 'weighted'.
        tabular_weight : float
            Weight given to tabular model probability. Used when method == 'weighted'.

        Returns
        -------
        np.ndarray
            Combined P(fraud=1) probability array.
        """
        nlp_proba = self.get_nlp_proba(df[text_col])
        tab_proba = self.get_tabular_proba(df)

        if self.method in ("weighted",):
            return nlp_weight * nlp_proba + tabular_weight * tab_proba
        else:
            # 'average' — equal weight regardless of arguments
            return 0.5 * nlp_proba + 0.5 * tab_proba

    def predict(
        self,
        df,
        text_col: str = "reviewText",
        threshold: float = 0.5,
        nlp_weight: float = 0.5,
        tabular_weight: float = 0.5,
    ) -> np.ndarray:
        """
        Return binary predictions by thresholding predict_proba_fusion output.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        text_col : str
            Name of the column containing raw review text.
        threshold : float
            Decision threshold (default 0.5).
        nlp_weight : float
            Weight for NLP probability.
        tabular_weight : float
            Weight for tabular probability.

        Returns
        -------
        np.ndarray
            Binary array of 0 / 1 predictions.
        """
        proba = self.predict_proba_fusion(df, text_col, nlp_weight, tabular_weight)
        return (proba >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Meta-classifier fusion
    # ------------------------------------------------------------------

    def fit_meta(self, df, y, text_col: str = "reviewText") -> "FusionModel":
        """
        Train a Logistic Regression meta-classifier on stacked base-model probabilities.

        Parameters
        ----------
        df : pd.DataFrame
            Training dataframe.
        y : array-like
            True binary labels (0 / 1).
        text_col : str
            Name of the column containing raw review text.

        Returns
        -------
        self
        """
        nlp_proba = self.get_nlp_proba(df[text_col])
        tab_proba = self.get_tabular_proba(df)

        # Stack as (n_samples, 2) feature matrix
        meta_X = np.column_stack([nlp_proba, tab_proba])

        self.meta_clf = LogisticRegression(max_iter=1000, random_state=42)
        self.meta_clf.fit(meta_X, y)
        print("[FusionModel] Meta-classifier fitted on stacked probabilities.")
        return self

    def predict_meta(self, df, text_col: str = "reviewText") -> np.ndarray:
        """
        Return P(fraud=1) from the meta-classifier (requires fit_meta to have been called).

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        text_col : str
            Name of the column containing raw review text.

        Returns
        -------
        np.ndarray
            P(fraud=1) from the meta-classifier.

        Raises
        ------
        RuntimeError
            If fit_meta() has not been called yet.
        """
        if self.meta_clf is None:
            raise RuntimeError("Call fit_meta() before predict_meta().")

        nlp_proba = self.get_nlp_proba(df[text_col])
        tab_proba = self.get_tabular_proba(df)
        meta_X = np.column_stack([nlp_proba, tab_proba])
        return self.meta_clf.predict_proba(meta_X)[:, 1]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialize the entire FusionModel to *path* using joblib."""
        joblib.dump(self, path)
        print(f"[FusionModel] Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "FusionModel":
        """Deserialize and return a FusionModel from *path*."""
        model = joblib.load(path)
        print(f"[FusionModel] Loaded ← {path}")
        return model
