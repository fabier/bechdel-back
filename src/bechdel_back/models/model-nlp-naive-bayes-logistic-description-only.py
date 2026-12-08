# %%
# To execute this "create model script"
# uv run python -m bechdel_back.models.model-nlp-naive-bayes-logistic-description-only

# %%
# Imports
print("Importing packages...")

import os
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
from google.cloud import storage
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from bechdel_back.data import load_ml_dataset
from bechdel_back.utils import (
    clean_punctuation_transformer,
    drop_rows_whose_column_is_not_of_type,
    lemmatize_transformer,
    remove_digits_transformer,
    to_lowercase_transformer,
    select_columns_transformer,
)

print("Importing packages... OK")


# %%
# To avoid permission issues with nltk data, you can set the NLTK_DATA environment variable to a directory where you have write permissions. For example:
# !export NLTK_DATA=$HOME/nltk_data
# !chmod -Rc go-w ${NLTK_DATA}

# %%
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")

# %%
# %%
# Variable definitions
model_timestamp = datetime.now().strftime("%Y%m%d%H%M")
MODEL_BASE_NAME = "model-nlp-naive-bayes-logistic-description-only"
MODEL_NAME_BINARY = f"{model_timestamp}-{MODEL_BASE_NAME}-binary.joblib"
MODEL_NAME_MULTICLASS = f"{model_timestamp}-{MODEL_BASE_NAME}-multiclass.joblib"
MODEL_PATH_BINARY = f"./models/{MODEL_NAME_BINARY}"
MODEL_PATH_MULTICLASS = f"./models/{MODEL_NAME_MULTICLASS}"
STORE_LOCALLY = True
STORE_DATA_IN_CLOUD = True
COLUMN_FOR_Y_BECHDEL_PASS = "bechdel_pass"
COLUMN_FOR_Y_BECHDEL_RATING = "bechdel_rating"

# %%
# Check that env variables are set
if STORE_DATA_IN_CLOUD:
    bucket_name = os.environ.get("BUCKET_NAME")
    if not bucket_name or not bucket_name.startswith("bechdel"):
        raise ValueError("env variable BUCKET_NAME is NOT defined or DOES NOT start with bechdel")

# %%
# %%
# Load dataset
print("Loading ML dataset... (can take a long time)")
dataset_cache = Path("df_for_model.csv")
cache_is_fresh = dataset_cache.exists() and (
    datetime.now() - datetime.fromtimestamp(dataset_cache.stat().st_mtime) < timedelta(hours=2)
)

if cache_is_fresh:
    df = pd.read_csv("df_for_model.csv")
else:
    df = load_ml_dataset(add_features=True)
    df.to_csv("df_for_model.csv", index=False)
print("Loading ML dataset... OK")

# %%
# %%
# Column selection
# columns_for_model = ["keywords"]
columns_for_model = ["description"]
columns_for_X = columns_for_model.copy()

# %%
# Create X and y dataframes
df_for_model = df[columns_for_model].copy()
X = df_for_model[columns_for_X]
y_bechdel_bechdel_pass = df[COLUMN_FOR_Y_BECHDEL_PASS].copy()
y_bechdel_bechdel_rating = df[COLUMN_FOR_Y_BECHDEL_RATING].copy()

# %%
# Keep only rows where the description is a string
X = X.loc[X["description"].map(lambda value: isinstance(value, str))]
y_bechdel_bechdel_pass = y_bechdel_bechdel_pass.loc[X.index]
y_bechdel_bechdel_rating = y_bechdel_bechdel_rating.loc[X.index]

# %%
description_preprocessor = make_pipeline(
    FunctionTransformer(lambda data: data.iloc[:, 0], validate=False),
    FunctionTransformer(clean_punctuation_transformer, validate=False),
    FunctionTransformer(to_lowercase_transformer, validate=False),
    FunctionTransformer(remove_digits_transformer, validate=False),
    FunctionTransformer(lemmatize_transformer, validate=False),
    TfidfVectorizer(max_features=160, smooth_idf=True),
)
binary_pipeline = make_pipeline(
    description_preprocessor,
    LogisticRegression(solver="saga", l1_ratio=0.5),
)
multiclass_pipeline = make_pipeline(description_preprocessor, MultinomialNB())

cv_results = cross_validate(binary_pipeline, X, y_bechdel_bechdel_pass, cv=5, scoring="accuracy")
print(f"LogisticRegression : Mean CV accuracy: {cv_results['test_score'].mean()}")
mean_accuracy_bechdel_pass = cv_results["test_score"].mean()

cv_results = cross_validate(multiclass_pipeline, X, y_bechdel_bechdel_rating, cv=5, scoring="accuracy")
print(f"MultinomialNB (max_features=160) : Mean CV accuracy: {cv_results['test_score'].mean()}")
mean_accuracy_bechdel_rating = cv_results["test_score"].mean()

# %%
# %%
# Fit model with full dataset
print(f"Fitting binary model with full dataset...")
binary_pipeline.fit(X, y_bechdel_bechdel_pass)
print(f"Fitting binary model with full dataset... OK")

# Serialize model
if STORE_LOCALLY:
    print(f"Storing binary model to {MODEL_PATH_BINARY}...")
    joblib.dump(binary_pipeline, MODEL_PATH_BINARY)
    print(f"Storing binary model to {MODEL_PATH_BINARY}... OK")

    # Store in cloud if option is selected
    if STORE_DATA_IN_CLOUD:
        print(f"Storing binary model to cloud as models/{MODEL_NAME_BINARY}...")
        client = storage.Client()
        bucket = client.bucket(bucket_name=bucket_name)
        blob = bucket.blob(f"models/{MODEL_NAME_BINARY}")
        blob.upload_from_filename(MODEL_PATH_BINARY)
        print(f"Storing binary model to cloud as models/{MODEL_NAME_BINARY}... OK")

# %%
# Fit model with full dataset
print(f"Fitting multiclass model with full dataset...")
multiclass_pipeline.fit(X, y_bechdel_bechdel_rating)
print(f"Fitting multiclass model with full dataset... OK")

# Serialize model
if STORE_LOCALLY:
    print(f"Storing multiclass model to {MODEL_PATH_MULTICLASS}...")
    joblib.dump(multiclass_pipeline, MODEL_PATH_MULTICLASS)
    print(f"Storing multiclass model to {MODEL_PATH_MULTICLASS}... OK")

    # Store in cloud if option is selected
    if STORE_DATA_IN_CLOUD:
        print(f"Storing multiclass model to cloud as models/{MODEL_NAME_MULTICLASS}...")
        client = storage.Client()
        bucket = client.bucket(bucket_name=bucket_name)
        blob = bucket.blob(f"models/{MODEL_NAME_MULTICLASS}")
        blob.upload_from_filename(MODEL_PATH_MULTICLASS)
        print(f"Storing multiclass model to cloud as models/{MODEL_NAME_MULTICLASS}... OK")

# %%
# Output statistics
print("")
if STORE_LOCALLY:
    print(f"Model for binary classification is available at :")
    print(f"models/{MODEL_NAME_BINARY}")
print(f"Mean accuracy: {mean_accuracy_bechdel_pass} for target {COLUMN_FOR_Y_BECHDEL_PASS}")

print("")
if STORE_LOCALLY:
    print(f"Model for multiclass classification is available at :")
    print(f"models/{MODEL_NAME_MULTICLASS}")
print(f"Mean accuracy: {mean_accuracy_bechdel_rating} for target {COLUMN_FOR_Y_BECHDEL_RATING}")

print("")
print("Process finished !")
