# To execute this "create model script"
# uv run python -m bechdel_back.models.model-xgboost-classifier-simple

# %% [markdown]
# # Bechdel — XGBoost

# %%
# Imports and configuration
from pathlib import Path
from datetime import datetime, timedelta
import os
import joblib
import pandas as pd
from dotenv import load_dotenv
from bechdel_back.data import load_ml_dataset
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    mean_absolute_error,
    roc_auc_score,
)
from google.cloud import storage
from xgboost import XGBClassifier

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
load_dotenv(ROOT / ".env", override=True)

model_timestamp = datetime.now().strftime("%Y%m%d%H%M")
MODEL_BASE_NAME = "model-xgboost-simple"
MODEL_NAME_BINARY = f"{model_timestamp}-{MODEL_BASE_NAME}-binary.joblib"
MODEL_NAME_MULTICLASS = f"{model_timestamp}-{MODEL_BASE_NAME}-multiclass.joblib"
MODEL_PATH_BINARY = f"./models/{MODEL_NAME_BINARY}"
MODEL_PATH_MULTICLASS = f"./models/{MODEL_NAME_MULTICLASS}"
STORE_LOCALLY = False
STORE_DATA_IN_CLOUD = False
COLUMN_FOR_Y_BECHDEL_PASS = "bechdel_pass"
COLUMN_FOR_Y_BECHDEL_RATING = "bechdel_rating"

# %%
# Load dataset and select columns
print("Data source:", os.getenv("DATA_SOURCE"))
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

numerical_columns = [
    "cast_female_ratio",
    "female_count_top5",
    "lead_female",
    "cast_count",
    "year",
    "writer_female_ratio",
    "director_female_ratio",
    "rating_global",
    "budget_mean",
    "duration",
]
categorical_columns = ["genre_2", "genre_3"]
X = df[numerical_columns + categorical_columns]
y_bechdel_rating = df[COLUMN_FOR_Y_BECHDEL_RATING].astype(int)
y_bechdel_binary = df[COLUMN_FOR_Y_BECHDEL_PASS].astype(int)
print("Movies:", len(y_bechdel_rating))
print(y_bechdel_rating.value_counts().sort_index())

X_bechdel_rating_train, X_bechdel_rating_test, y_bechdel_rating_train, y_bechdel_rating_test = train_test_split(
    X, y_bechdel_rating, test_size=0.2, random_state=42, stratify=y_bechdel_rating
)
X_bechdel_binary_train, X_bechdel_binary_test, y_bechdel_binary_train, y_bechdel_binary_test = train_test_split(
    X, y_bechdel_binary, test_size=0.2, random_state=42, stratify=y_bechdel_binary
)

# %%
# Create and train the model
preprocessor = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), numerical_columns),
        (
            "cat",
            make_pipeline(
                SimpleImputer(missing_values=pd.NA, strategy="constant", fill_value="Unknown"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            categorical_columns,
        ),
    ]
)

pipeline_model_multiclass = make_pipeline(
    preprocessor,
    XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=2,
        tree_method="hist",
        random_state=42,
        n_jobs=16,
    ),
)

sample_weights = compute_sample_weight("balanced", y_bechdel_rating_train) ** 0.7
pipeline_model_multiclass.fit(
    X_bechdel_rating_train, y_bechdel_rating_train, xgbclassifier__sample_weight=sample_weights
)

# %%
# Evaluate multiclass and pass/fail predictions
y_bechdel_rating_pred = pipeline_model_multiclass.predict(X_bechdel_rating_test)
y_bechdel_rating_proba = pipeline_model_multiclass.predict_proba(X_bechdel_rating_test)
y_bechdel_binary_test = (y_bechdel_rating_test == 3).astype(int)
y_bechdel_binary_pred = (y_bechdel_rating_pred == 3).astype(int)
pass_probability = y_bechdel_rating_proba[:, list(pipeline_model_multiclass.classes_).index(3)]

print("Multiclass classification")
print(classification_report(y_bechdel_rating_test, y_bechdel_rating_pred, zero_division=0))
print("Pass/fail classification")
print(classification_report(y_bechdel_binary_test, y_bechdel_binary_pred, zero_division=0))

pd.DataFrame(
    {
        "Multiclass": {
            "accuracy": accuracy_score(y_bechdel_rating_test, y_bechdel_rating_pred),
            "f1_macro": f1_score(y_bechdel_rating_test, y_bechdel_rating_pred, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y_bechdel_rating_test, y_bechdel_rating_pred),
            "mae": mean_absolute_error(y_bechdel_rating_test, y_bechdel_rating_pred),
        },
        "Pass/Fail": {
            "accuracy": accuracy_score(y_bechdel_binary_test, y_bechdel_binary_pred),
            "f1_macro": f1_score(y_bechdel_binary_test, y_bechdel_binary_pred, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y_bechdel_binary_test, y_bechdel_binary_pred),
            "roc_auc": roc_auc_score(y_bechdel_binary_test, pass_probability),
        },
    }
).round(4)

# %%
# Export model and optionally upload to Google Cloud Storage
pipeline_model_binary = make_pipeline(
    preprocessor,
    XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=2,
        tree_method="hist",
        random_state=42,
        n_jobs=16,
    ),
)
pipeline_model_binary.fit(X_bechdel_binary_train, y_bechdel_binary_train)
if STORE_LOCALLY:
    print(f"Storing binary model to {MODEL_PATH_BINARY}...")
    MODEL_PATH_BINARY.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline_model_binary, MODEL_PATH_BINARY, compress=3)
    print(f"Storing binary model to {MODEL_PATH_BINARY}... OK")

    if STORE_DATA_IN_CLOUD:
        bucket_name = os.getenv("BUCKET_NAME")
        if not bucket_name or not bucket_name.startswith("bechdel"):
            raise ValueError("BUCKET_NAME must start with bechdel.")
        bucket = storage.Client().bucket(bucket_name)
        bucket.blob(f"models/{MODEL_NAME_BINARY}").upload_from_filename(str(MODEL_PATH_BINARY))
        print(f"Uploaded: gs://{bucket_name}/models/{MODEL_NAME_BINARY}")


# %%
pipeline_model_multiclass.fit(
    X_bechdel_rating_train, y_bechdel_rating_train, xgbclassifier__sample_weight=sample_weights
)
if STORE_LOCALLY:
    print(f"Storing multiclass model to {MODEL_PATH_MULTICLASS}...")
    MODEL_PATH_MULTICLASS.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline_model_multiclass, MODEL_PATH_MULTICLASS, compress=3)
    print(f"Storing multiclass model to {MODEL_PATH_MULTICLASS}... OK")

    if STORE_DATA_IN_CLOUD:
        bucket_name = os.getenv("BUCKET_NAME")
        if not bucket_name or not bucket_name.startswith("bechdel"):
            raise ValueError("BUCKET_NAME must start with bechdel.")
        bucket = storage.Client().bucket(bucket_name)
        bucket.blob(f"models/{MODEL_NAME_MULTICLASS}").upload_from_filename(str(MODEL_PATH_MULTICLASS))
        print(f"Uploaded: gs://{bucket_name}/models/{MODEL_NAME_MULTICLASS}")

# %%
# Output statistics
print("")
print(f"Model for binary classification is available at :")
print(f"models/{MODEL_NAME_BINARY}")
print(
    f"Mean accuracy: {accuracy_score(y_bechdel_binary_test, y_bechdel_binary_pred)} for target {COLUMN_FOR_Y_BECHDEL_PASS}"
)

print("")
print(f"Model for multiclass classification is available at :")
print(f"models/{MODEL_NAME_MULTICLASS}")
print(
    f"Mean accuracy: {accuracy_score(y_bechdel_rating_test, y_bechdel_rating_pred)} for target {COLUMN_FOR_Y_BECHDEL_RATING}"
)

print("")
print("Process finished !")
