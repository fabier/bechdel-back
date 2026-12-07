"""Reusable parsing and serialization utilities."""

import ast
import json
import string

import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

NO_PUNCTUATION_TRANS = str.maketrans("", "", string.punctuation)
NO_DIGITS_TRANS = str.maketrans("", "", string.digits)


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


def clean_punctuation(text: str):
    """Remove punctuation from text."""
    if not isinstance(text, str):
        print(f"Warning: Expected string but got {type(text)}. Returning empty string.")
        return ""
    return text.translate(NO_PUNCTUATION_TRANS)


def to_lowercase(text: str):
    """Convert text to lowercase."""
    return text.lower()


def remove_digits(text: str):
    """Remove digits from text."""
    return text.translate(NO_DIGITS_TRANS)


def lemmatize(text: str):
    """Lemmatize the text using NLTK's WordNetLemmatizer."""
    word_tokens = word_tokenize(text)
    wnl = WordNetLemmatizer()
    # Lemmatizing the verbs
    verb_lemmatized = [wnl.lemmatize(word, pos="v") for word in word_tokens]  # v --> verbs

    # 2 - Lemmatizing the nouns
    noun_lemmatized = [wnl.lemmatize(word, pos="n") for word in verb_lemmatized]  # n --> nouns

    return " ".join(noun_lemmatized)
