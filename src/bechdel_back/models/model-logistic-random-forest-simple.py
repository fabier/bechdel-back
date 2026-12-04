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
from datetime import datetime

print("Importing packages... OK")

# %%
# Variable definitions
model_timestamp = datetime.now().strftime("%Y%m%d%H%M")
MODEL_NAME = f"{model_timestamp}-model-logistic-random-forest-simple.joblib"
MODEL_PATH = f"./models/{MODEL_NAME}"
STORE_DATA_IN_CLOUD = False

# Check that env variables are set
if STORE_DATA_IN_CLOUD:
    bucket_name = os.environ.get("BUCKET_NAME")
    if not bucket_name or not bucket_name.startswith("bechdel"):
        raise ValueError("env variable BUCKET_NAME is NOT defined or DOES NOT start with bechdel")

# %%
# Load dataset
print("Loading ML dataset... (can take a long time)")
df = load_ml_dataset(add_features=True)
print("Loading ML dataset... OK")

# %%
df.columns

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
    "bechdel_rating",
    "bechdel_pass",
    "dubious",
]

columns_for_X = columns_for_model.copy()
columns_for_X.remove("bechdel_rating")
columns_for_X.remove("bechdel_pass")
columns_for_X.remove("dubious")
column_for_y = "bechdel_rating"

# %%
# Create X and y dataframes
df_for_model = df[columns_for_model].copy()
X = df_for_model[columns_for_X]
y = df_for_model[column_for_y]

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
    RandomForestClassifier(max_depth=20, max_leaf_nodes=20, min_impurity_decrease=1e-4, n_jobs=-1),
)
print("Pipeline model initialized OK")

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y)
# RandomForestClassifier(max_depth=100, max_features=10, min_impurity_decrease=1e-3)
hyperparameters = {
    "randomforestclassifier__max_depth": [5, 10, 15, 20, 30, 50],
    "randomforestclassifier__max_leaf_nodes": [10, 20, 50, 100, 150, 200, 500],
    "randomforestclassifier__min_impurity_decrease": [1e-4],
}
randomized_search_CV = RandomizedSearchCV(
    pipeline_model,
    hyperparameters,
    n_iter=500,
    verbose=2,
    cv=3,
)
randomized_search_CV.fit(X=X, y=y)
best_pipeline = randomized_search_CV.best_estimator_
best_pipeline

# %%
# Cross validate model
print("Cross validating model...")
cv_results = cross_validate(pipeline_model, X, y, cv=5, scoring="accuracy", verbose=0)
mean_accuracy = cv_results["test_score"].mean()
print(f"Cross validating model... OK - Mean accuracy: {mean_accuracy}")

# %%
# Fit model with full dataset
print(f"Fitting model with full dataset...")
pipeline_model.fit(X, y)
print(f"Fitting model with full dataset... OK")

# %%
# Serialize model
print(f"Storing model to {MODEL_PATH}...")
joblib.dump(pipeline_model, MODEL_PATH)
print(f"Storing model to {MODEL_PATH}... OK")

# %%
# Store in cloud if option is selected
if STORE_DATA_IN_CLOUD:
    print(f"Storing model to cloud as models/{MODEL_NAME}...")
    client = storage.Client()
    bucket = client.bucket(bucket_name=bucket_name)
    blob = bucket.blob(f"models/{MODEL_NAME}")
    blob.upload_from_filename(MODEL_PATH)
    print(f"Storing model to cloud as models/{MODEL_NAME}... OK")

# %%
# Output statistics
print("Process finished !")
print(f"Model is available at path : models/{MODEL_NAME}")
print(f"Mean accuracy: {mean_accuracy}")
