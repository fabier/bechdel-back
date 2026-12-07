# To execute this "create model script"
# uv run python -m bechdel_back.models.model-logistic-random-forest-simple

# %%
# Imports
print("Importing packages...")

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from bechdel_back.data import load_ml_dataset
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, r2_score, f1_score, precision_score, roc_auc_score
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.model_selection import cross_validate
import joblib
from google.cloud import storage
import os
from datetime import datetime, timedelta

print("Importing packages... OK")

# %%
# Variable definitions
model_timestamp = datetime.now().strftime("%Y%m%d%H%M")
MODEL_BASE_NAME = "model-logistic-random-forest-simple"
MODEL_NAME_BINARY = f"{model_timestamp}-{MODEL_BASE_NAME}-binary.joblib"
MODEL_NAME_MULTICLASS = f"{model_timestamp}-{MODEL_BASE_NAME}-multiclass.joblib"
MODEL_PATH_BINARY = f"./models/{MODEL_NAME_BINARY}"
MODEL_PATH_MULTICLASS = f"./models/{MODEL_NAME_MULTICLASS}"
STORE_LOCALLY = False
STORE_DATA_IN_CLOUD = False
COLUMN_FOR_Y_BECHDEL_PASS = "bechdel_pass"
COLUMN_FOR_Y_BECHDEL_RATING = "bechdel_rating"

# Check that env variables are set
if STORE_DATA_IN_CLOUD:
    bucket_name = os.environ.get("BUCKET_NAME")
    if not bucket_name or not bucket_name.startswith("bechdel"):
        raise ValueError("env variable BUCKET_NAME is NOT defined or DOES NOT start with bechdel")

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
# Column selection
columns_for_model = [
    "imdb_id",
    "tmdb_id",
    "original_title",
    "year",
    "release_date",
    "genres",
    "genre_principal",
    "genre_1",
    "genre_2",
    "genre_3",
    "duration",
    "description",
    "directors",
    "writers",
    "stars",
    "cast",
    "crew",
    "keywords",
    "country_origin",
    "productions",
    "localisation",
    "original_language",
    "poster_url",
    "imdb_mpa",
    "tmdb_popularity",
    "imdb_budget_usd",
    "tmdb_budget",
    "budget_mean",
    "gross_mean",
    "roi",
    "imdb_rating_mean",
    "imdb_votes_total",
    "tmdb_rating_mean",
    "tmdb_votes_total",
    "movielens_rating_mean",
    "movielens_votes_total",
    "rating_global",
    "votes_total",
    "cast_count",
    "cast_female_ratio",
    "female_count_top5",
    "lead_female",
    "director_female_ratio",
    "writer_female_ratio",
]

columns_for_X = columns_for_model.copy()

# %%
# Create X and y dataframes
df_for_model = df[columns_for_model].copy()
X = df_for_model[columns_for_X]
y_bechdel_bechdel_pass = df[COLUMN_FOR_Y_BECHDEL_PASS].copy()
y_bechdel_bechdel_rating = df[COLUMN_FOR_Y_BECHDEL_RATING].copy()

# %%
# Create pipeline model
str_selector = make_column_selector(dtype_include=str)
num_selector = make_column_selector(dtype_include=np.number)
zero_imputer_preprocessor = make_column_transformer(
    (SimpleImputer(strategy="constant", fill_value=0), num_selector)
).set_output(transform="pandas")
min_max_preprocessor = make_column_transformer((MinMaxScaler(), num_selector)).set_output(transform="pandas")
pipeline_model = make_pipeline(
    zero_imputer_preprocessor,
    min_max_preprocessor,
    RandomForestClassifier(
        # n_estimators=100,
        # min_samples_split=None,
        # min_samples_leaf=None,
        # max_features=None,
        max_depth=20,
        max_leaf_nodes=20,
        # class_weight=None,
        min_impurity_decrease=1e-4,
        n_jobs=-1,
    ),
)
print("Pipeline model initialized OK")

# %%
# Cross validate model
print("Cross validating model for bechdel pass...")
cv_results = cross_validate(pipeline_model, X, y_bechdel_bechdel_pass, cv=5, scoring="accuracy", verbose=0)
mean_accuracy_bechdel_pass = cv_results["test_score"].mean()
print(f"Mean accuracy: {mean_accuracy_bechdel_pass} for target {COLUMN_FOR_Y_BECHDEL_PASS}")

print("Cross validating model for bechdel rating...")
cv_results = cross_validate(pipeline_model, X, y_bechdel_bechdel_rating, cv=5, scoring="accuracy", verbose=0)
mean_accuracy_bechdel_rating = cv_results["test_score"].mean()
print(f"Mean accuracy: {mean_accuracy_bechdel_rating} for target {COLUMN_FOR_Y_BECHDEL_RATING}")

# %%
# Fit model with full dataset
print(f"Fitting binary model with full dataset...")
pipeline_model.fit(X, y_bechdel_bechdel_pass)
print(f"Fitting binary model with full dataset... OK")

# Serialize model
if STORE_LOCALLY:
    print(f"Storing binary model to {MODEL_PATH_BINARY}...")
    joblib.dump(pipeline_model, MODEL_PATH_BINARY)
    print(f"Storing binary model to {MODEL_PATH_BINARY}... OK")

# Store in cloud if option is selected
if STORE_LOCALLY and STORE_DATA_IN_CLOUD:
    print(f"Storing binary model to cloud as models/{MODEL_NAME_BINARY}...")
    client = storage.Client()
    bucket = client.bucket(bucket_name=bucket_name)
    blob = bucket.blob(f"models/{MODEL_NAME_BINARY}")
    blob.upload_from_filename(MODEL_PATH_BINARY)
    print(f"Storing binary model to cloud as models/{MODEL_NAME_BINARY}... OK")

# %%
# Fit model with full dataset
print(f"Fitting multiclass model with full dataset...")
pipeline_model.fit(X, y_bechdel_bechdel_rating)
print(f"Fitting multiclass model with full dataset... OK")

# Serialize model
if STORE_LOCALLY:
    print(f"Storing multiclass model to {MODEL_PATH_MULTICLASS}...")
    joblib.dump(pipeline_model, MODEL_PATH_MULTICLASS)
    print(f"Storing multiclass model to {MODEL_PATH_MULTICLASS}... OK")

# Store in cloud if option is selected
if STORE_LOCALLY and STORE_DATA_IN_CLOUD:
    print(f"Storing multiclass model to cloud as models/{MODEL_NAME_MULTICLASS}...")
    client = storage.Client()
    bucket = client.bucket(bucket_name=bucket_name)
    blob = bucket.blob(f"models/{MODEL_NAME_MULTICLASS}")
    blob.upload_from_filename(MODEL_PATH_MULTICLASS)
    print(f"Storing multiclass model to cloud as models/{MODEL_NAME_MULTICLASS}... OK")

# %%
# Output statistics
print("")
print(f"Model for binary classification is available at :")
print(f"models/{MODEL_NAME_BINARY}")
print(f"Mean accuracy: {mean_accuracy_bechdel_pass} for target {COLUMN_FOR_Y_BECHDEL_PASS}")

print("")
print(f"Model for multiclass classification is available at :")
print(f"models/{MODEL_NAME_MULTICLASS}")
print(f"Mean accuracy: {mean_accuracy_bechdel_rating} for target {COLUMN_FOR_Y_BECHDEL_RATING}")

print("")
print("Process finished !")
