# %% [markdown]
# # Antoine — Hybrid model

# %% [markdown]
# ## Imports

# %%
print("Importing packages...")
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from importlib.metadata import version

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from catboost import CatBoostClassifier
from sklearn import config_context, set_config
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from bechdel_back.data import load_ml_dataset
from bechdel_back.features import FEATURES, add_features
from bechdel_back.utils import extract_key

set_config(transform_output="default")
print("Importing packages... OK")

# %% [markdown]
# ## Variable definitions

# %%
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
load_dotenv(ROOT / ".env")

model_timestamp = datetime.now(ZoneInfo("Europe/Paris")).strftime("%Y%m%d%H%M")
MODEL_BASE_NAME = "model-hybrid-ML-TF-NLP"
MODEL_NAME_MULTICLASS = f"{model_timestamp}-{MODEL_BASE_NAME}-multiclass.joblib"
MODEL_NAME_BINARY = MODEL_NAME_MULTICLASS  # Both predictions use the same ML bundle.
MODEL_PATH_BINARY = f"./models/{MODEL_NAME_BINARY}"
MODEL_PATH_MULTICLASS = f"./models/{MODEL_NAME_MULTICLASS}"
# Re-export the measured model by default; no new training.
USE_EXISTING_MODEL = True
SOURCE_MODEL_PATH = ROOT / "models" / "antoine_hybrid" / "models.joblib"
STORE_LOCALLY = True
STORE_DATA_IN_CLOUD = False
COLUMN_FOR_Y_BECHDEL_PASS = "bechdel_pass"
COLUMN_FOR_Y_BECHDEL_RATING = "bechdel_rating"

if STORE_DATA_IN_CLOUD:
    bucket_name = os.environ.get("BUCKET_NAME")
    if not bucket_name or not bucket_name.startswith("bechdel"):
        raise ValueError("env variable BUCKET_NAME is NOT defined or DOES NOT start with bechdel")
    if not STORE_LOCALLY:
        raise ValueError("Set STORE_LOCALLY=True to export the models before uploading them.")

TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENCODER_DEVICE = "cpu"
SEED = 42
N_FOLDS = 5
ITERATIONS = 350
EPOCHS = 39
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
HGB_WEIGHT = 0.25
DEEP_WEIGHT = 0.50
DECISION_WEIGHTS = np.array([1.1, 1.0, 1.0, 1.0])
keras.utils.set_random_seed(SEED)

# %% [markdown]
# ## Load dataset

# %%
if not USE_EXISTING_MODEL:
    df = load_ml_dataset(add_features=True)
    df = df.loc[df.imdb_id.notna() & df[COLUMN_FOR_Y_BECHDEL_RATING].isin([0, 1, 2, 3])].reset_index(drop=True)
    assert len(df) > 0 and df.imdb_id.is_unique
    print("Films:", len(df))

# %% [markdown]
# ## Column selection

# %%
NUMERIC_COLUMNS = ["year", "duration", "rating_global", "budget_mean"] + FEATURES
GENRE_COLUMNS = ["genre_principal", "genre_1", "genre_2", "genre_3", "original_language"]
CATEGORICAL_COLUMNS = GENRE_COLUMNS

# %% [markdown]
# ## Feature preparation

# %%
def prepare_inputs(films, text_encoder):
    data = films.copy()
    if not set(FEATURES).issubset(data.columns):
        data = add_features(data.drop(columns=FEATURES, errors="ignore"))
    X = data[NUMERIC_COLUMNS + GENRE_COLUMNS].copy()
    X[NUMERIC_COLUMNS] = X[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    X[GENRE_COLUMNS] = X[GENRE_COLUMNS].astype("string").fillna("Unknown").astype(str)
    descriptions = data["description"].fillna("").astype(str).str.strip().tolist()
    keywords = [", ".join(extract_key(value, "name")) for value in data["keywords"]]
    vectors = text_encoder.encode(descriptions + keywords, batch_size=32,
        normalize_embeddings=True, show_progress_bar=False)
    vectors[np.array(descriptions + keywords) == ""] = 0
    text_embeddings = np.column_stack([vectors[:len(data)], vectors[len(data):]])
    text_frame = pd.DataFrame(text_embeddings, index=X.index,
        columns=[f"embedding_{i}" for i in range(text_embeddings.shape[1])])
    text_frame["text"] = [(description + " " + keyword).strip() or "missingtext"
        for description, keyword in zip(descriptions, keywords)]
    return X.reset_index(drop=True), text_frame.reset_index(drop=True), text_embeddings

# %% [markdown]
# ## Create X and y dataframes

# %%
if not USE_EXISTING_MODEL:
    text_encoder = SentenceTransformer(TEXT_MODEL, device=ENCODER_DEVICE)
    text_encoder.max_seq_length = 128
    X, text_frame, text_embeddings = prepare_inputs(df, text_encoder)
    embedding_columns = [column for column in text_frame if column != "text"]
    print("Tabular features:", X.shape[1], "| MiniLM dimensions:", text_embeddings.shape[1])
    y = df[COLUMN_FOR_Y_BECHDEL_RATING].to_numpy(dtype=int)
    y_bechdel_pass = df[COLUMN_FOR_Y_BECHDEL_PASS].to_numpy(dtype=int)

# %% [markdown]
# ## Prepare stacking

# %%
if not USE_EXISTING_MODEL:
    # Keep the same learning population and stacking partitions.
    development_indices, _ = train_test_split(
        np.arange(len(X)), test_size=0.20, random_state=SEED, stratify=y
    )
    train_indices, extra_indices = train_test_split(
        development_indices, test_size=0.15, random_state=SEED, stratify=y[development_indices]
    )
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    splits = [(train_indices[a], train_indices[b]) for a, b in cv.split(train_indices, y[train_indices])]
    splits.append((train_indices, extra_indices))
    # The last fit produces the seven models to export, without new predictions.
    splits.append((development_indices, np.array([], dtype=int)))

    direct_probabilities = np.zeros((len(X), 4))
    hierarchy_probabilities = np.zeros((len(X), 4))
    nlp_probabilities = np.zeros((len(X), 4))
    hgb_probabilities = np.zeros((len(X), 4))

    catboost_params = dict(iterations=ITERATIONS, depth=5, learning_rate=0.05,
        l2_leaf_reg=5, random_seed=SEED, thread_count=8, verbose=False,
        allow_writing_files=False, cat_features=CATEGORICAL_COLUMNS)
    print("Training movies:", len(development_indices))

# %% [markdown]
# ## Fit ML and NLP models

# %%
if not USE_EXISTING_MODEL:
    for fold, (fit_indices, predict_indices) in enumerate(splits, 1):
        print("Fold", fold, "/", len(splits), flush=True)
        X_train, X_pred = X.iloc[fit_indices], X.iloc[predict_indices]
        y_train = y[fit_indices]
        failure_mask = y_train < 3
        y_binary = y_bechdel_pass[fit_indices]
        sample_weights = compute_sample_weight("balanced", y_train) ** 0.25
        binary_weights = np.where(y_train == 2, 1.5, 1.0)
        failure_weights = compute_sample_weight("balanced", y_train[failure_mask]) ** 0.25

        # 1. CatBoost: direct, pass/fail and failure-only classifiers
        direct_model = CatBoostClassifier(**catboost_params)
        direct_model.fit(X_train, y_train, sample_weight=sample_weights)
        binary_model = CatBoostClassifier(**catboost_params)
        binary_model.fit(X_train, y_binary, sample_weight=binary_weights)
        failure_model = CatBoostClassifier(**catboost_params)
        failure_model.fit(X_train.iloc[failure_mask], y_train[failure_mask], sample_weight=failure_weights)

        # HistGradientBoosting: fit the encoder on the training films only.
        hgb_preprocessing = ColumnTransformer([
            ("numbers", "passthrough", NUMERIC_COLUMNS),
            ("genres", OneHotEncoder(handle_unknown="ignore", sparse_output=False), GENRE_COLUMNS),
        ], sparse_threshold=0)
        X_hgb_train = hgb_preprocessing.fit_transform(X_train)

        hgb_model = HistGradientBoostingClassifier(
            max_iter=ITERATIONS, learning_rate=0.05, max_depth=5,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=SEED,
        )
        hgb_model.fit(X_hgb_train, y_train, sample_weight=sample_weights)
        if len(predict_indices):
            hgb_probabilities[predict_indices] = hgb_model.predict_proba(hgb_preprocessing.transform(X_pred))

        # 2. NLP: TF-IDF + MiniLM (PCA reduces the embedding dimensions)
        text_preprocessing = ColumnTransformer([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True, dtype=np.float32), "text"),
            ("minilm", Pipeline([
                ("pca", PCA(n_components=32, random_state=SEED, svd_solver="randomized")),
                ("scaler", StandardScaler()),
            ]), embedding_columns),
        ], sparse_threshold=1.0)
        X_text_train = text_preprocessing.fit_transform(text_frame.iloc[fit_indices])

        nlp_model = LogisticRegression(C=0.5, max_iter=500)
        nlp_model.fit(X_text_train, y_train, sample_weight=sample_weights)
        nlp_binary_model = LogisticRegression(C=0.5, max_iter=500)
        nlp_binary_model.fit(X_text_train, y_binary, sample_weight=binary_weights)
        nlp_failure_model = LogisticRegression(C=0.5, max_iter=500)
        nlp_failure_model.fit(X_text_train[failure_mask], y_train[failure_mask], sample_weight=failure_weights)

        if not len(predict_indices):
            continue
        X_text_pred = text_preprocessing.transform(text_frame.iloc[predict_indices])

        # 3. Predict only on films outside this training fold
        direct_probabilities[predict_indices] = direct_model.predict_proba(X_pred)
        nlp_probabilities[predict_indices] = nlp_model.predict_proba(X_text_pred)
        pass_probability = 0.7 * binary_model.predict_proba(X_pred)[:, 1] + 0.3 * nlp_binary_model.predict_proba(X_text_pred)[:, 1]
        failure_probabilities = 0.8 * failure_model.predict_proba(X_pred) + 0.2 * nlp_failure_model.predict_proba(X_text_pred)
        # Joint probability = probability of failure × conditional failure score.
        hierarchy_probabilities[predict_indices, :3] = failure_probabilities * (1 - pass_probability[:, None])
        hierarchy_probabilities[predict_indices, 3] = pass_probability

    # Every probability row must contain four finite values adding up to one.
    for probabilities in [direct_probabilities, hierarchy_probabilities, nlp_probabilities, hgb_probabilities]:
        assert np.isfinite(probabilities).all() and np.allclose(probabilities[development_indices].sum(axis=1), 1)
    print("Fitting ML and NLP models... OK")

# %% [markdown]
# ## Create TensorFlow model

# %%
if not USE_EXISTING_MODEL:
    base_probabilities = (0.45 * direct_probabilities + 0.35 * hierarchy_probabilities + 0.15 * nlp_probabilities) / 0.95
    anchor_probabilities = (1 - HGB_WEIGHT) * base_probabilities + HGB_WEIGHT * hgb_probabilities

    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    imputer.fit(X.iloc[train_indices][NUMERIC_COLUMNS])
    X_num = imputer.transform(X[NUMERIC_COLUMNS])
    scaler = StandardScaler()
    scaler.fit(X_num[train_indices])
    X_num = scaler.transform(X_num)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(X.iloc[train_indices][GENRE_COLUMNS])
    X_cat = encoder.transform(X[GENRE_COLUMNS])

    small_pca = PCA(n_components=16, random_state=SEED, svd_solver="randomized")
    small_pca.fit(text_embeddings[train_indices])
    X_text = small_pca.transform(text_embeddings)
    small_scaler = StandardScaler()
    small_scaler.fit(X_text[train_indices])
    X_text = small_scaler.transform(X_text)

    X_deep = np.column_stack([X_num, X_cat, X_text,
                              direct_probabilities, hierarchy_probabilities, nlp_probabilities, hgb_probabilities]).astype("float32")
    print(X_deep.shape)

    reach_1 = anchor_probabilities[:, 1:].sum(axis=1)
    reach_2_given_1 = anchor_probabilities[:, 2:].sum(axis=1) / np.maximum(reach_1, 1e-7)
    reach_3_given_2 = anchor_probabilities[:, 3] / np.maximum(anchor_probabilities[:, 2:].sum(axis=1), 1e-7)
    criterion_probabilities = np.clip(np.column_stack([reach_1, reach_2_given_1, reach_3_given_2]), 1e-5, 1 - 1e-5)
    anchor_logits = np.log(criterion_probabilities / (1 - criterion_probabilities)).astype("float32")

    movie_input = keras.Input(shape=(X_deep.shape[1],))
    base_logits = keras.Input(shape=(3,))
    correction_model = keras.Sequential([
        keras.layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.10),
        keras.layers.Dense(16, activation="relu", kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dense(3, kernel_initializer="zeros", bias_initializer="zeros"),
    ])
    correction = correction_model(movie_input)
    corrected_logits = keras.layers.Add()([base_logits, correction])
    criterion_probabilities = keras.layers.Activation("sigmoid")(corrected_logits)
    # Convert the three conditional probabilities into four class probabilities.
    criterion1, criterion2, criterion3 = keras.ops.split(criterion_probabilities, 3, axis=1)
    score0 = 1 - criterion1
    score1 = criterion1 * (1 - criterion2)
    score2 = criterion1 * criterion2 * (1 - criterion3)
    score3 = criterion1 * criterion2 * criterion3
    output = keras.layers.Concatenate()([score0, score1, score2, score3])
    model = keras.Model([movie_input, base_logits], output)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# %% [markdown]
# ## Fit TensorFlow model

# %%
if not USE_EXISTING_MODEL:
    print(f"Fitting TensorFlow model for {EPOCHS} epochs...")
    model.fit(
        [X_deep[development_indices], anchor_logits[development_indices]], y[development_indices],
        sample_weight=compute_sample_weight("balanced", y[development_indices]) ** 0.20,
        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
    )
    print("Fitting TensorFlow model... OK")

# %% [markdown]
# ## Load trained components

# %%
if USE_EXISTING_MODEL:
    artifacts = joblib.load(SOURCE_MODEL_PATH)
    if not isinstance(artifacts, dict) or artifacts.get("settings", {}).get("fusion") != "hierarchy_and_deep":
        raise ValueError("SOURCE_MODEL_PATH must point to the existing hybrid component export.")
    if set(artifacts["columns"]) != set(NUMERIC_COLUMNS + GENRE_COLUMNS):
        raise ValueError("The source model uses different input features.")
    keras_path = SOURCE_MODEL_PATH.with_name(artifacts.get("keras_model_file", "model.keras"))
    model = keras.models.load_model(keras_path, compile=False)
    encoder_source = os.environ.get("MINILM_PATH") or artifacts["text_model"]
    text_encoder = SentenceTransformer(encoder_source, device="cpu", local_files_only=True)
    text_encoder.max_seq_length = artifacts["max_seq_length"]
    print("Trained components loaded; no new training.")
else:
    settings = {
        "hgb_weight": HGB_WEIGHT, "deep_weight": DEEP_WEIGHT,
        "decision_weights": DECISION_WEIGHTS.tolist(),
        "fusion": "hierarchy_and_deep", "best_epoch": EPOCHS,
    }
    artifacts = {
        "direct": direct_model, "binary": binary_model, "failure": failure_model,
        "hgb": hgb_model, "hgb_preprocessing": hgb_preprocessing,
        "text_preprocessing": text_preprocessing,
        "nlp": nlp_model, "nlp_binary": nlp_binary_model, "nlp_failure": nlp_failure_model,
        "imputer": imputer, "scaler": scaler, "encoder": encoder,
        "small_pca": small_pca, "small_scaler": small_scaler,
        "columns": X.columns.tolist(), "NUM": NUMERIC_COLUMNS, "GENRES": GENRE_COLUMNS,
        "text_model": TEXT_MODEL, "max_seq_length": 128, "settings": settings,
    }

# %% [markdown]
# ## Prediction function

# %%
def predict_hybrid(models, films):
    with config_context(transform_output="default"):
        X, text_frame, text_embeddings = prepare_inputs(films, models["text_encoder"])
        X = X[models["columns"]]
        settings = models["settings"]
        direct_probabilities = models["direct"].predict_proba(X)
        X_nlp = models["text_preprocessing"].transform(text_frame)
        nlp_probabilities = models["nlp"].predict_proba(X_nlp)
        pass_probability = 0.7 * models["binary"].predict_proba(X)[:, 1] + 0.3 * models["nlp_binary"].predict_proba(X_nlp)[:, 1]
        failure_probabilities = 0.8 * models["failure"].predict_proba(X) + 0.2 * models["nlp_failure"].predict_proba(X_nlp)
        hierarchy_probabilities = np.column_stack([failure_probabilities * (1 - pass_probability[:, None]), pass_probability])
        X_hgb = models["hgb_preprocessing"].transform(X)
        hgb_probabilities = models["hgb"].predict_proba(X_hgb)
        base_probabilities = (0.45*direct_probabilities + 0.35*hierarchy_probabilities + 0.15*nlp_probabilities) / 0.95
        hgb_weight = settings["hgb_weight"]
        anchor_probabilities = (1-hgb_weight)*base_probabilities + hgb_weight*hgb_probabilities

        X_num = models["imputer"].transform(X[models["NUM"]])
        X_num = models["scaler"].transform(X_num)
        X_cat = models["encoder"].transform(X[models["GENRES"]])
        X_text = models["small_scaler"].transform(models["small_pca"].transform(text_embeddings))
        X_deep = np.column_stack([X_num, X_cat, X_text,
                                  direct_probabilities, hierarchy_probabilities, nlp_probabilities, hgb_probabilities]).astype("float32")
        reach_1 = anchor_probabilities[:, 1:].sum(axis=1)
        reach_2_given_1 = anchor_probabilities[:, 2:].sum(axis=1) / np.maximum(reach_1, 1e-7)
        reach_3_given_2 = anchor_probabilities[:, 3] / np.maximum(anchor_probabilities[:, 2:].sum(axis=1), 1e-7)
        criterion_probabilities = np.clip(np.column_stack([reach_1, reach_2_given_1, reach_3_given_2]), 1e-5, 1-1e-5)
        anchor_logits = np.log(criterion_probabilities/(1-criterion_probabilities)).astype("float32")

        deep_probabilities = models["deep_model"].predict([X_deep, anchor_logits], verbose=0)
        deep_weight = settings["deep_weight"]
        probabilities = (1 - deep_weight) * hierarchy_probabilities + deep_weight * deep_probabilities
        decision_scores = probabilities * settings["decision_weights"]
        predicted_score = decision_scores.argmax(axis=1)

        assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)

        results = pd.DataFrame(probabilities, columns=["p0", "p1", "p2", "p3"], index=films.index)
        if "imdb_id" in films:
            results.insert(0, "imdb_id", films.imdb_id.to_numpy())
        results["bechdel_rating"] = predicted_score
        results["bechdel_pass"] = (predicted_score == 3).astype(int)
        results["binary_prediction"] = (probabilities[:, 3] >= 0.5).astype(int)
        return results

# %% [markdown]
# ## Create pipeline model

# %%
class HybridModel:
    def __init__(self, models):
        self.models = models
        raw_columns = [column for column in models["columns"] if column not in FEATURES]
        self.feature_names_in_ = np.array(raw_columns + ["cast", "crew", "description", "keywords"], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self.classes_ = np.arange(4)

    def predict_proba(self, data):
        return predict_hybrid(self.models, data)[["p0", "p1", "p2", "p3"]].to_numpy()

    def predict_with_confidence(self, data):
        probabilities = self.predict_proba(data)
        scores = (probabilities * self.models["settings"]["decision_weights"]).argmax(axis=1)
        return scores, probabilities[np.arange(len(scores)), scores]

    def predict(self, data):
        return self.predict_with_confidence(data)[0]

pipeline_model = HybridModel(dict(artifacts, deep_model=model, text_encoder=text_encoder))
pipeline_model.versions_ = {name: version(name) for name in [
    "cloudpickle", "joblib", "numpy", "pandas", "scikit-learn", "catboost",
    "sentence-transformers", "torch", "transformers", "tokenizers", "keras",
]}
pipeline_model.versions_["tensorflow"] = tf.__version__

# %% [markdown]
# ## Serialize model

# %%
if STORE_LOCALLY:
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    print(f"Storing complete pipeline to {MODEL_PATH_MULTICLASS}...")
    with open(ROOT / MODEL_PATH_MULTICLASS, "wb") as file:
        cloudpickle.dump(pipeline_model, file, protocol=5)
    print("Storing complete pipeline... OK")

# %% [markdown]
# ## Store in cloud if option is selected

# %%
if STORE_LOCALLY and STORE_DATA_IN_CLOUD:
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name=bucket_name)
    blob = bucket.blob(f"models/{MODEL_NAME_MULTICLASS}")
    blob.upload_from_filename(str(ROOT / MODEL_PATH_MULTICLASS))
    print("Storing complete pipeline to cloud... OK")

# %% [markdown]
# ## Output statistics

# %%
if STORE_LOCALLY:
    print("Complete pipeline:", MODEL_PATH_MULTICLASS)
    print(f"API configuration: MODEL_PATH={MODEL_PATH_MULTICLASS}")
else:
    print("Pipeline remains in memory: STORE_LOCALLY=False.")
if STORE_DATA_IN_CLOUD:
    print(f"Cloud pipeline: gs://{bucket_name}/models/{MODEL_NAME_MULTICLASS}")
print("Process finished !")
