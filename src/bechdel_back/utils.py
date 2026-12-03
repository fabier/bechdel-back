"""Reusable parsing and serialization utilities."""
import ast
import json

import pandas as pd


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
    items = [item.get(key) if isinstance(item, dict) else item
             for item in parse_list(value)]
    return list(dict.fromkeys(item.strip() for item in items
                              if isinstance(item, str) and item.strip()))


def nullable_int(value):
    """Convert a nullable integer to a JSON-compatible value."""
    return None if pd.isna(value) else int(value)
