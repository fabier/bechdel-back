"""Reusable parsing and serialization utilities."""

import ast
import json
import string

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Prerequisites
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")

NO_PUNCTUATION_TRANS = str.maketrans("", "", string.punctuation)
NO_DIGITS_TRANS = str.maketrans("", "", string.digits)
STOP_WORDS = set(stopwords.words("english"))
STOP_WORDS.difference_update(
    set(["he", "she", "he's", "she's", "he'll", "himself", "herself", "she'll", "his", "her", "him", "he'd", "she'd"])
)


def parse_list(value):
    """Read lists, JSON/Python list strings and legacy comma-separated names."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError, TypeError):
            pass
    return [part.strip() for part in value.split(",") if part.strip()]


def extract_key(value, key):
    """Extract distinct, nonempty strings from dictionaries or plain strings."""
    items = [item.get(key) if isinstance(item, dict) else item for item in parse_list(value)]
    return list(dict.fromkeys(item.strip() for item in items if isinstance(item, str) and item.strip()))


def nullable_int(value):
    """Convert a nullable integer to a JSON-compatible value."""
    return None if pd.isna(value) else int(value)


def remove_stopwords(text: str):
    word_tokens = word_tokenize(text)
    stopwords_removed = [w for w in word_tokens if w not in STOP_WORDS]
    return " ".join(stopwords_removed)


def remove_stopwords_transformer(df: pd.DataFrame):
    return df.apply(remove_stopwords)


def clean_punctuation_transformer(df: pd.DataFrame):
    return df.apply(clean_punctuation)


def clean_punctuation(text: str):
    """Remove punctuation from text."""
    return text.translate(NO_PUNCTUATION_TRANS) if text else ""


def to_lowercase_transformer(df: pd.DataFrame):
    return df.apply(to_lowercase)


def to_lowercase(text: str):
    """Convert text to lowercase."""
    return text.lower()


def remove_digits_transformer(df: pd.DataFrame):
    return df.apply(remove_digits)


def remove_digits(text: str):
    """Remove digits from text."""
    return text.translate(NO_DIGITS_TRANS)


def lemmatize_transformer(df: pd.DataFrame):
    return df.apply(lemmatize)


def lemmatize(text: str):
    """Lemmatize the text using NLTK's WordNetLemmatizer."""
    word_tokens = word_tokenize(text)
    wnl = WordNetLemmatizer()
    # Lemmatizing the verbs
    verb_lemmatized = [wnl.lemmatize(word, pos="v") for word in word_tokens]  # v --> verbs

    # 2 - Lemmatizing the nouns
    noun_lemmatized = [wnl.lemmatize(word, pos="n") for word in verb_lemmatized]  # n --> nouns

    return " ".join(noun_lemmatized)


def select_columns_transformer(columns):
    return lambda x: x[columns]


def drop_rows_whose_column_is_not_of_type(column_name, expected_type):
    """Return a transformer that drops rows whose column value has the wrong type."""

    def transform(X):
        return X.loc[X[column_name].map(lambda value: isinstance(value, expected_type))]

    return transform


# Définition des FunctionTransformer
def to_float_function(df: pd.DataFrame):
    return df.astype("float64")


def to_obj_function(df: pd.DataFrame):
    return df.astype("object").fillna(np.nan)


def nan_preprocessor_function(df: pd.DataFrame):
    return df.replace({pd.NA: np.nan})


def to_translate(df: pd.DataFrame):
    return df.iloc[:, 0]


def to_dense_transformer(df: pd.DataFrame):
    return df.toarray() if hasattr(df, "toarray") else df
