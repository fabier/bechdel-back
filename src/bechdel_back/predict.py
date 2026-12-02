"""
This module loads a trained machine learning model and makes predictions on new data.
"""

import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from bechdel_back.cloud_utils import download_blob, most_recent_blob_from_filename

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


def predict(model, data):
    """Make predictions using the loaded model and input data."""
    return (model.predict(data), model.predict_proba(data).max(axis=1))

if __name__ == "__main__":
    # Example usage
    model = load_model(MODEL_PATH)

    # Sample input data
    sample_data = pd.DataFrame({'year': [2020]})

    # Run predictions
    print(f'Bechdel Test score: {predict(model, sample_data)[0]} with a probability of {predict(model, sample_data)[1]}')
