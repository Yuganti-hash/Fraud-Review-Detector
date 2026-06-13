"""
feature_engineering_text.py
----------------------------
TF-IDF feature builder for the fraud-review-detector project.
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import spmatrix


class TextFeatureBuilder:
    """
    Wraps scikit-learn's TfidfVectorizer with convenience methods for
    fitting, transforming, persisting, and reloading the vectoriser.

    Attributes
    ----------
    vectoriser : TfidfVectorizer or None
        The fitted vectoriser; ``None`` until ``fit_tfidf`` or
        ``fit_transform_tfidf`` is called.
    """

    def __init__(self):
        self.vectoriser: TfidfVectorizer | None = None

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def fit_tfidf(self, corpus: pd.Series | list, max_features: int = 10_000) -> "TextFeatureBuilder":
        """
        Fit a TF-IDF vectoriser on *corpus*.

        Parameters
        ----------
        corpus : pd.Series or list of str
            Collection of preprocessed documents.
        max_features : int, optional
            Maximum number of vocabulary tokens (default 10 000).

        Returns
        -------
        self
            For method chaining.
        """
        self.vectoriser = TfidfVectorizer(
            max_features=max_features,
            sublinear_tf=True,        # apply log(1 + tf) scaling
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b[a-zA-Z][a-zA-Z]+\b",  # alphabetic tokens ≥2 chars
            ngram_range=(1, 2),       # unigrams + bigrams
        )
        self.vectoriser.fit(corpus)
        return self

    def transform_tfidf(self, corpus: pd.Series | list) -> spmatrix:
        """
        Transform *corpus* using the already-fitted vectoriser.

        Parameters
        ----------
        corpus : pd.Series or list of str
            Collection of preprocessed documents.

        Returns
        -------
        scipy.sparse matrix
            TF-IDF feature matrix of shape (n_documents, max_features).

        Raises
        ------
        RuntimeError
            If ``fit_tfidf`` has not been called first.
        """
        if self.vectoriser is None:
            raise RuntimeError(
                "Vectoriser is not fitted yet. Call fit_tfidf() first."
            )
        return self.vectoriser.transform(corpus)

    def fit_transform_tfidf(self, corpus: pd.Series | list, max_features: int = 10_000) -> spmatrix:
        """
        Fit *and* transform *corpus* in a single step.

        Parameters
        ----------
        corpus : pd.Series or list of str
            Collection of preprocessed documents.
        max_features : int, optional
            Maximum number of vocabulary tokens (default 10 000).

        Returns
        -------
        scipy.sparse matrix
            TF-IDF feature matrix.
        """
        self.fit_tfidf(corpus, max_features=max_features)
        return self.vectoriser.transform(corpus)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Persist the fitted vectoriser to *path* using joblib.

        Parameters
        ----------
        path : str
            File path (e.g. ``models/tfidf_vectoriser.pkl``).

        Raises
        ------
        RuntimeError
            If the vectoriser has not been fitted yet.
        """
        if self.vectoriser is None:
            raise RuntimeError(
                "Nothing to save — fit the vectoriser first."
            )
        joblib.dump(self.vectoriser, path)
        print(f"[TextFeatureBuilder] Vectoriser saved → {path}")

    def load(self, path: str) -> "TextFeatureBuilder":
        """
        Load a previously saved vectoriser from *path*.

        Parameters
        ----------
        path : str
            File path of the saved vectoriser.

        Returns
        -------
        self
            For method chaining.
        """
        self.vectoriser = joblib.load(path)
        print(f"[TextFeatureBuilder] Vectoriser loaded ← {path}")
        return self
