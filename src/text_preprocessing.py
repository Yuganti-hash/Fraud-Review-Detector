"""
text_preprocessing.py
---------------------
Text cleaning and normalisation utilities for the fraud-review-detector project.
"""

import re
import string

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------------------
# Download required NLTK resources (silent if already present)
# ---------------------------------------------------------------------------
for _resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{_resource}")
    except LookupError:
        nltk.download(_resource, quiet=True)


class TextPreprocessor:
    """
    A lightweight text-preprocessing pipeline for English review text.

    Steps (applied in order by ``preprocess``):
        1. clean_text        – lowercase, strip URLs / punctuation / numbers
        2. remove_stopwords  – drop common English stopwords
        3. lemmatize         – reduce words to their base form
    """

    def __init__(self):
        self._stop_words: set = set(stopwords.words("english"))
        self._lemmatizer: WordNetLemmatizer = WordNetLemmatizer()
        # Compile patterns once for efficiency
        self._url_pattern = re.compile(
            r"http\S+|www\.\S+", re.IGNORECASE
        )
        self._number_pattern = re.compile(r"\d+")
        self._whitespace_pattern = re.compile(r"\s+")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean_text(self, text: str) -> str:
        """
        Lowercase, remove URLs, punctuation, numbers, and extra whitespace.

        Parameters
        ----------
        text : str
            Raw input string.

        Returns
        -------
        str
            Cleaned string.
        """
        if not isinstance(text, str):
            return ""

        # 1. Lowercase
        text = text.lower()

        # 2. Remove URLs
        text = self._url_pattern.sub(" ", text)

        # 3. Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))

        # 4. Remove numbers
        text = self._number_pattern.sub(" ", text)

        # 5. Strip extra whitespace
        text = self._whitespace_pattern.sub(" ", text).strip()

        return text

    def remove_stopwords(self, text: str) -> str:
        """
        Remove English stopwords from whitespace-tokenised text.

        Parameters
        ----------
        text : str
            Pre-cleaned string.

        Returns
        -------
        str
            String with stopwords removed.
        """
        if not isinstance(text, str):
            return ""
        tokens = text.split()
        filtered = [w for w in tokens if w not in self._stop_words]
        return " ".join(filtered)

    def lemmatize(self, text: str) -> str:
        """
        Lemmatise each token using NLTK's WordNetLemmatizer.

        Parameters
        ----------
        text : str
            String with stopwords already removed.

        Returns
        -------
        str
            Lemmatised string.
        """
        if not isinstance(text, str):
            return ""
        tokens = text.split()
        lemmatised = [self._lemmatizer.lemmatize(w) for w in tokens]
        return " ".join(lemmatised)

    def preprocess(self, text: str) -> str:
        """
        Full pipeline: clean → remove stopwords → lemmatise.

        Parameters
        ----------
        text : str
            Raw input string.

        Returns
        -------
        str
            Fully preprocessed string.
        """
        text = self.clean_text(text)
        text = self.remove_stopwords(text)
        text = self.lemmatize(text)
        return text

    def preprocess_series(self, series: pd.Series) -> pd.Series:
        """
        Apply ``preprocess`` to every element of a pandas Series.

        Parameters
        ----------
        series : pd.Series
            Series of raw text strings.

        Returns
        -------
        pd.Series
            Series of preprocessed strings with the same index.
        """
        return series.apply(self.preprocess)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_texts = [
        "This product is AMAZING!!! I bought it for $29.99 at https://amazon.com. Totally worth it!!",
        "Worst purchase ever... The item arrived broken, and customer service was absolutely useless. 1/5 stars.",
        "I've been using this for 3 months now & it works perfectly. No issues whatsoever. Highly recommended!",
    ]

    preprocessor = TextPreprocessor()

    print("=" * 70)
    print("TextPreprocessor — before / after demo")
    print("=" * 70)

    for i, raw in enumerate(sample_texts, start=1):
        cleaned = preprocessor.preprocess(raw)
        print(f"\nSample {i}:")
        print(f"  BEFORE : {raw}")
        print(f"  AFTER  : {cleaned}")

    print("\n" + "=" * 70)
