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

from sklearn import set_config
set_config(transform_output="pandas")

MODEL_PATH = 'models/simple_log_reg_year.joblib'


def load_model(model_path: str):
    """Load a trained model from the specified file path."""
    return joblib.load(open(model_path,"rb"))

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
