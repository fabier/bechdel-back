# %% [markdown]
# # Bechdel — XGBoost

# %%
# Imports and configuration
from pathlib import Path
from datetime import datetime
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
from sklearn.metrics import classification_report, accuracy_score, f1_score, balanced_accuracy_score, mean_absolute_error, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
load_dotenv(ROOT / ".env", override=True)
STORE_DATA_IN_CLOUD = False
MODEL_NAME = f"{datetime.now():%Y%m%d%H%M}-model-xgboost-simple.joblib"
MODEL_PATH = ROOT / "models" / MODEL_NAME

# %%
# Load dataset and select columns
print("Data source:", os.getenv("DATA_SOURCE"))
df = load_ml_dataset(add_features=True)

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
    "duration"
]
categorical_columns = ["genre_2", "genre_3"]
X = df[numerical_columns + categorical_columns]
y = df["bechdel_rating"].astype(int)
print("Movies:", len(y))
print(y.value_counts().sort_index())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# %%
# Create and train the model
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numerical_columns),
    ("cat", make_pipeline(
        SimpleImputer(missing_values=pd.NA, strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ), categorical_columns)
])

pipeline_model = make_pipeline(preprocessor, XGBClassifier(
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
    n_jobs=16
))

sample_weights = compute_sample_weight("balanced", y_train) ** 0.7
pipeline_model.fit(X_train, y_train, xgbclassifier__sample_weight=sample_weights)

# %%
# Evaluate multiclass and pass/fail predictions
y_pred = pipeline_model.predict(X_test)
y_proba = pipeline_model.predict_proba(X_test)
y_test_binary = (y_test == 3).astype(int)
y_pred_binary = (y_pred == 3).astype(int)
pass_probability = y_proba[:, list(pipeline_model.classes_).index(3)]

print("Multiclass classification")
print(classification_report(y_test, y_pred, zero_division=0))
print("Pass/fail classification")
print(classification_report(y_test_binary, y_pred_binary, zero_division=0))

pd.DataFrame({
    "Multiclass": {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred)
    },
    "Pass/Fail": {
        "accuracy": accuracy_score(y_test_binary, y_pred_binary),
        "f1_macro": f1_score(y_test_binary, y_pred_binary, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test_binary, y_pred_binary),
        "roc_auc": roc_auc_score(y_test_binary, pass_probability)
    }
}).round(4)

# %%
# Export model and optionally upload to Google Cloud Storage
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline_model, MODEL_PATH, compress=3)
print("Model saved:", MODEL_PATH)

if STORE_DATA_IN_CLOUD:
    from google.cloud import storage

    bucket_name = os.getenv("BUCKET_NAME")
    if not bucket_name or not bucket_name.startswith("bechdel"):
        raise ValueError("BUCKET_NAME must start with bechdel.")
    bucket = storage.Client().bucket(bucket_name)
    bucket.blob(f"models/{MODEL_NAME}").upload_from_filename(str(MODEL_PATH))
    print(f"Uploaded: gs://{bucket_name}/models/{MODEL_NAME}")
