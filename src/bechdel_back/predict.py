"""
This module loads a trained machine learning model and makes predictions on new data.
"""

import joblib
import pandas as pd

from bechdel_back.cloud_utils import download_blob
from bechdel_back.features import add_features, FEATURES

from sklearn import set_config
import os

set_config(transform_output="pandas")

BUCKET_NAME = os.environ.get("BUCKET_NAME")
MODEL_SOURCE = os.environ.get("MODEL_SOURCE")
MODEL_PATH = os.environ.get("MODEL_PATH")


def load_model(model_path: str):
    """
    Load a trained model from the specified file path.

    If model is stored in GCS Google Cloud Storage and if the file does not exist,
    then this function downloads the model and stores it locally to the same path
    """
    if MODEL_SOURCE == "gcs" and not os.path.exists(model_path):
        print(f"Downloading model from GCS : {model_path}...")
        download_blob(
            bucket_name=BUCKET_NAME,
            source_blob_name=model_path,
            destination_file_name=model_path,
        )
        print(f"Model downloaded from GCS")
    return joblib.load(open(model_path, "rb"))


def prepare_model_input(model, data):
    """Build the exact training columns from a selected movie."""
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        raise ValueError("The model does not expose its training feature names.")
    expected = list(expected)
    if set(expected) & {"bechdel_rating", "bechdel_pass", "dubious"}:
        raise ValueError("The model requires target or annotation columns.")
    if set(expected) & set(FEATURES) and not set(FEATURES).issubset(data.columns):
        if not {"cast", "crew"}.issubset(data.columns):
            raise ValueError("This model requires a movie IMDb ID, not only a year.")
        data = add_features(data.drop(columns=FEATURES, errors="ignore"), add_embeddings=True, add_cast_expanded=True)
    missing = set(expected) - set(data.columns)
    if missing:
        raise ValueError(f"Missing model input columns: {sorted(missing)}")
    # Preserve missing values for the fitted preprocessing pipeline.
    inputs = data[expected].copy()
    for column in inputs.select_dtypes(include="number"):
        inputs[column] = inputs[column].astype(float)
    return inputs


def predict(model, data):
    """Make predictions using the loaded model and input data."""
    return (model.predict(data), model.predict_proba(data).max(axis=1))
