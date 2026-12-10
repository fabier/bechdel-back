# %% [markdown]
# uv run python -m bechdel_back.models.model-best-minilm-casting
# # Best model
#
# Configuration → données → préparation → entraînement → évaluation → export.

# %%
import os
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                     if (p / "src/bechdel_back").is_dir()), Path.cwd())
model_timestamp = datetime.now().strftime("%Y%m%d%H%M")
MODEL_BASE_NAME = "model-best-minilm-casting"
MODEL_NAME = f"{model_timestamp}-{MODEL_BASE_NAME}.joblib"
MODEL_PATH = PROJECT_ROOT / "models" / MODEL_NAME
STORE_LOCALLY = True
STORE_DATA_IN_CLOUD = False
TRAIN_MODEL_WITH_FULL_DATA_BEFORE_SERIALIZATION = False
COLUMN_FOR_Y_BECHDEL_PASS = "bechdel_pass"
COLUMN_FOR_Y_BECHDEL_RATING = "bechdel_rating"
CASCADE_WEIGHT = 0.5
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CONTEXT_CATEGORICAL_COLUMNS = ["genre_1", "genre_2", "genre_3", "original_language"]
CONTEXT_NUMERIC_COLUMNS = ["cast_count", "duration"]

# Même stockage GCS que les autres modèles du projet.
if STORE_DATA_IN_CLOUD:
    if not STORE_LOCALLY:
        raise ValueError("Activer STORE_LOCALLY pour envoyer le modèle exporté dans le cloud.")
    bucket_name = os.environ.get("BUCKET_NAME")
    if not bucket_name or not bucket_name.startswith("bechdel"):
        raise ValueError("BUCKET_NAME doit être défini et commencer par 'bechdel'.")


# %%
# NLTK doit être prêt avant l'import des helpers du projet.
import sys, os, nltk
nltk_dir = Path(sys.prefix) / "nltk_data"
nltk_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
nltk_dir.chmod(0o700)
os.environ["NLTK_DATA"] = str(nltk_dir)
nltk.data.path.insert(0, str(nltk_dir))
for package, resource in [("stopwords", "corpora/stopwords"), ("punkt", "tokenizers/punkt"),
                          ("punkt_tab", "tokenizers/punkt_tab"), ("wordnet", "corpora/wordnet.zip")]:
    try:
        nltk.data.find(resource)
    except LookupError:
        if not nltk.download(package, download_dir=str(nltk_dir), quiet=True, force=True):
            raise RuntimeError(f"Impossible de télécharger la ressource NLTK : {package}")


# %%
import numpy as np
import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
from sklearn import config_context
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from bechdel_back.data import load_ml_dataset
from bechdel_back.models_constants import COLUMNS_OF_INTEREST
from bechdel_back.features import parse_credits, unique_people, cast_order, gender, cast_features, crew_features, FEATURES
from bechdel_back.utils import (
    extract_key, clean_punctuation_transformer, lemmatize_transformer,
    remove_digits_transformer, remove_stopwords_transformer, to_lowercase_transformer,
    nan_preprocessor_function, to_float_function, to_obj_function,
    to_translate, to_dense_transformer,
)


# %%
# Réutilise le cache complet déjà employé pour les expériences.
cache_candidates = [PROJECT_ROOT / "notebooks/df_for_best_model.csv",
                    PROJECT_ROOT / "df_for_best_model.csv",
                    PROJECT_ROOT / "models/experiments/best_model_minilm_casting/df_for_best_model.csv",
                    PROJECT_ROOT / "models/experiments/best_model_classifieur_direct/df_for_best_model.csv",
                    PROJECT_ROOT / "notebooks/df_for_best_model_simple.csv"]
cache_path = next((p for p in cache_candidates if p.exists()), None)
if cache_path is not None:
    data = pd.read_csv(cache_path)
else:
    data = load_ml_dataset(add_features=True)
    cache_path = PROJECT_ROOT / "notebooks/df_for_best_model_simple.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(cache_path, index=False)
    data = pd.read_csv(cache_path)  # mêmes types inférés que la base
print("Films :", len(data), "| cache :", cache_path)


# %%
TARGET_COLUMNS = [COLUMN_FOR_Y_BECHDEL_PASS, COLUMN_FOR_Y_BECHDEL_RATING]
FEATURE_COLUMNS = [c for c in COLUMNS_OF_INTEREST
                   if c not in TARGET_COLUMNS
                   and not c.startswith(("keyword_encoding_", "genre_encoding_"))]
FEATURE_COLUMNS = list(dict.fromkeys(
    FEATURE_COLUMNS + ["keywords", "cast"] + CONTEXT_CATEGORICAL_COLUMNS + CONTEXT_NUMERIC_COLUMNS
))
# Les seules entrées demandées à l’API sont les données brutes du film.
DERIVED_COLUMNS = set(FEATURES) | {f"cast_{i}_is_female" for i in range(10)}
RAW_FEATURE_COLUMNS = list(dict.fromkeys(
    [c for c in FEATURE_COLUMNS if c not in DERIVED_COLUMNS] + ["cast", "crew"]
))
missing = set(RAW_FEATURE_COLUMNS + TARGET_COLUMNS) - set(data.columns)
if missing:
    raise ValueError(f"Colonnes brutes manquantes : {sorted(missing)}")
# Conserve les types du cache de référence pour les prétraitements existants.
MODEL_DTYPES = {c: data[c].dtype if c in data else
                (object if c.startswith("cast_") and c.endswith("_is_female") else float)
                for c in FEATURE_COLUMNS}
X = data[RAW_FEATURE_COLUMNS].copy()
y = data[COLUMN_FOR_Y_BECHDEL_RATING].copy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Train :", len(X_train), "| test :", len(X_test))


# %%
# Composants sklearn embarqués dans le modèle ; aucun fichier Python externe.
CAST_FEATURES = ["female_top3", "female_top10", "female_top20", "gender_coverage",
                 "first_female_rank", "second_female_rank", "female_weighted_ratio",
                 "female_top10_ratio"]

class CastFeatureAdder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        rows = []
        for value in X["cast"]:
            people = unique_people(sorted(parse_credits(value), key=cast_order))
            known = np.array([gender(p) in {"1", "2"} for p in people])
            female = np.array([gender(p) == "1" for p in people])
            ranks = np.flatnonzero(female) + 1
            w = 1 / np.sqrt(np.arange(1, len(people) + 1))
            rows.append([
                female[:3].sum() if len(people) else np.nan,
                female[:10].sum() if len(people) else np.nan,
                female[:20].sum() if len(people) else np.nan,
                known.mean() if len(people) else np.nan,
                ranks[0] if len(ranks) else np.nan,
                ranks[1] if len(ranks) > 1 else np.nan,
                w[female].sum() / w[known].sum() if known.any() else np.nan,
                female[:10].sum() / known[:10].sum() if known[:10].any() else np.nan,
            ])
        result = X.drop(columns="cast").copy()
        result[CAST_FEATURES] = np.asarray(rows, dtype=float)
        return result


class MiniLMText(TransformerMixin, BaseEstimator):
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=32, is_keywords=True):
        self.model_name = model_name
        self.batch_size = batch_size
        self.is_keywords = is_keywords

    def fit(self, X, y=None):
        if not hasattr(self, "encoder_"):
            self.encoder_ = SentenceTransformer(self.model_name, device="cpu")
        self.encoder_.max_seq_length = 128
        return self

    def __sklearn_clone__(self):
        # Partage uniquement les poids préentraînés figés ; les PCA restent indépendantes.
        new = type(self)(self.model_name, self.batch_size, self.is_keywords)
        if hasattr(self, "encoder_"):
            new.encoder_ = self.encoder_
        return new

    def transform(self, X):
        if self.is_keywords:
            texts = [", ".join(extract_key(v, "name")) for v in X.iloc[:, 0]]
        else:
            texts = X.iloc[:, 0].fillna("").astype(str).tolist()
        vectors = self.encoder_.encode(texts, batch_size=self.batch_size,
                                      normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        vectors[np.array([not text for text in texts])] = 0
        return vectors

class FixedFusionClassifier(ClassifierMixin, BaseEstimator):
    """Trois seuils ordinaux + un modèle direct ; poids fixes."""
    def __init__(self, estimator, cascade_weight=0.5):
        self.estimator = estimator
        self.cascade_weight = cascade_weight

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y, dtype=int)
        if not np.array_equal(np.unique(y), np.arange(4)):
            raise ValueError("Les quatre classes 0, 1, 2, 3 sont requises.")
        self.classes_ = np.arange(4)
        self.n_features_in_ = X.shape[1]
        self.ordinal_models_ = [clone(self.estimator).fit(X, (y > threshold).astype(int))
                                for threshold in range(3)]
        self.direct_model_ = clone(self.estimator).fit(X, y)
        return self

    def predict_proba(self, X):
        cumulative = np.column_stack([m.predict_proba(X)[:, 1] for m in self.ordinal_models_])
        cumulative = np.minimum.accumulate(cumulative, axis=1)
        ordinal = np.column_stack([1 - cumulative[:, 0],
                                   cumulative[:, 0] - cumulative[:, 1],
                                   cumulative[:, 1] - cumulative[:, 2], cumulative[:, 2]])
        ordinal = np.clip(ordinal, 0, 1)
        direct = self.direct_model_.predict_proba(X)
        return self.cascade_weight * ordinal + (1 - self.cascade_weight) * direct

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class RawMovieClassifier(ClassifierMixin, BaseEstimator):
    """Préparation brute et pipeline appris, dans le même fichier modèle."""
    def __init__(self, estimator, raw_columns, model_columns, model_dtypes):
        self.estimator = estimator
        self.raw_columns = raw_columns
        self.model_columns = model_columns
        self.model_dtypes = model_dtypes

    @property
    def feature_names_in_(self):
        # Contrat lu par le prepare_model_input() existant de l’API.
        return np.asarray(self.raw_columns, dtype=object)

    @property
    def feature_columns_(self):
        return list(self.raw_columns)

    def prepare(self, X):
        result = X[self.raw_columns].copy()
        rows = [{**cast_features(cast), **crew_features(crew)}
                for cast, crew in zip(result["cast"], result["crew"])]
        extra = pd.DataFrame(rows, index=result.index, columns=FEATURES)
        result = pd.concat([result, extra], axis=1)
        # Même logique que create_cast_splitted_columns() : ordre brut et gender == 1.
        casts = [parse_credits(value) for value in result["cast"]]
        for column in self.model_columns:
            if column.startswith("cast_") and column.endswith("_is_female"):
                position = int(column.split("_")[1])
                result[column] = [people[position].get("gender") == 1
                                  if len(people) > position else np.nan for people in casts]
        return result[self.model_columns].astype(self.model_dtypes)

    def fit(self, X, y):
        with config_context(transform_output="default"):
            self.estimator.fit(self.prepare(X), y)
        self.classes_ = self.estimator.classes_
        self.n_features_in_ = len(self.raw_columns)
        return self

    def predict_proba(self, X):
        with config_context(transform_output="default"):
            return self.estimator.predict_proba(self.prepare(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# %%
to_float = FunctionTransformer(to_float_function)
to_obj = FunctionTransformer(to_obj_function)
nan_preprocessor = FunctionTransformer(nan_preprocessor_function)

# Déf des pipeline selon types de datas
description_imputer = SimpleImputer(strategy="constant", fill_value="")
description_imputer.set_output(transform="pandas")
description_preprocessor = make_pipeline(
    description_imputer,
    FunctionTransformer(to_translate),
    FunctionTransformer(clean_punctuation_transformer),
    FunctionTransformer(to_lowercase_transformer),
    FunctionTransformer(remove_digits_transformer),
    FunctionTransformer(remove_stopwords_transformer),
    FunctionTransformer(lemmatize_transformer),
    TfidfVectorizer(max_features=5000, smooth_idf=True),
)

num_pipeline = Pipeline(
    [("to_float", to_float), ("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]
)

cat_pipeline = Pipeline(
    [
        ("to_obj", to_obj),
        ("imputer", SimpleImputer(strategy="constant", fill_value="No_value")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=10)),
    ]
)  # min_freq : garde que les données avec au moins 10 films qui l'ont

bin_pipeline = Pipeline(
    [
        ("to_float", to_float),
        ("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

# Sélecteur de colonnes par types de données
cat_selector = make_column_selector(dtype_include=str)
num_selector = make_column_selector(dtype_include=np.number, pattern=r"^(?!lead_female$|cst_.*_is_female).*")
bin_selector = make_column_selector(dtype_include=object, dtype_exclude=str)

# Déf du preprocessor
transformers = []
transformers.append(("description", description_preprocessor, ["description"]))
transformers.extend(
    [
        ("bin", bin_pipeline, bin_selector),
        ("num", num_pipeline, num_selector),
        ("cat", cat_pipeline, cat_selector),
        ("bin_with_na", bin_pipeline, ["lead_female"]),
    ]
)
preprocessor = ColumnTransformer(transformers)


# %%
# Numériques : prétraitement existant. Genres/langue : encodage catégoriel explicite.
base_columns = [c for c in FEATURE_COLUMNS
                if c not in ["cast", "keywords"] + CONTEXT_CATEGORICAL_COLUMNS] + CAST_FEATURES
# Un seul encodeur préentraîné pour les deux textes ; aucune PCA ajustée ici.
keywords_encoder = MiniLMText(MINILM_MODEL, is_keywords=True).fit(X_train[["keywords"]])
synopsis_encoder = MiniLMText(MINILM_MODEL, is_keywords=False)
synopsis_encoder.encoder_ = keywords_encoder.encoder_
combined_preprocessor = ColumnTransformer([
    ("base", preprocessor, base_columns),
    ("context", cat_pipeline, CONTEXT_CATEGORICAL_COLUMNS),
    ("minilm", make_pipeline(
        keywords_encoder, PCA(n_components=32, random_state=42), StandardScaler()
    ), ["keywords"]),
    ("minilm_synopsis", make_pipeline(
        synopsis_encoder, PCA(n_components=32, random_state=42), StandardScaler()
    ), ["description"]),
])
pipeline_best_model = Pipeline([
    ("nan_preprocessor", nan_preprocessor),
    ("casting", CastFeatureAdder()),
    ("preprocessor", combined_preprocessor),
    ("to_dense", FunctionTransformer(to_dense_transformer)),
    ("model", FixedFusionClassifier(
        HistGradientBoostingClassifier(max_iter=500, learning_rate=0.02, max_depth=2,
                                       min_samples_leaf=55, l2_regularization=10.0, random_state=42),
        cascade_weight=CASCADE_WEIGHT,
    )),
])

# Enveloppe embarquée : l’API reçoit uniquement les colonnes brutes.
pipeline_best_model = RawMovieClassifier(
    pipeline_best_model, RAW_FEATURE_COLUMNS, FEATURE_COLUMNS, MODEL_DTYPES
)


# %%
pipeline_best_model.fit(X_train, y_train)
print("Entraînement terminé.")


# %%
probabilities = pipeline_best_model.predict_proba(X_test)
predictions = probabilities.argmax(axis=1)
metrics = pd.Series({
    "accuracy": accuracy_score(y_test, predictions),
    "f1_macro": f1_score(y_test, predictions, average="macro"),
    "f1_class2": f1_score(y_test, predictions, labels=[2], average="macro", zero_division=0),
    "binary_accuracy": accuracy_score(data.loc[X_test.index, COLUMN_FOR_Y_BECHDEL_PASS],
                                      probabilities[:, 3] >= 0.5),
})
print(metrics)
print(classification_report(y_test, predictions, zero_division=0))


# %%
if STORE_LOCALLY:
    import gzip
    import cloudpickle
    if TRAIN_MODEL_WITH_FULL_DATA_BEFORE_SERIALIZATION:
        pipeline_best_model.fit(X, y)
    pipeline_best_model.test_metrics_ = metrics.to_dict()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # joblib.load lit ce conteneur ; code des adaptateurs et poids MiniLM sont inclus.
    with gzip.open(MODEL_PATH, "wb", compresslevel=3) as stream:
        cloudpickle.dump(pipeline_best_model, stream)
    print("Modèle exporté :", MODEL_PATH)
else:
    print("Aucun fichier exporté : STORE_LOCALLY=False.")

# Envoie le même fichier unique dans le bucket du projet.
if STORE_LOCALLY and STORE_DATA_IN_CLOUD:
    from google.cloud import storage
    client = storage.Client()
    bucket = client.bucket(bucket_name=bucket_name)
    blob = bucket.blob(f"models/{MODEL_NAME}")
    blob.upload_from_filename(str(MODEL_PATH))
    print(f"Modèle envoyé : gs://{bucket_name}/models/{MODEL_NAME}")


# %% [markdown]
# ## Utilisation dans l’API
#
# Le modèle expose les **colonnes brutes** via `feature_names_in_` et `feature_columns_`, conformément au `prepare_model_input()` existant du projet.
#
# ```python
# model = joblib.load(MODEL_PATH)  # une seule fois au démarrage
# scores = model.predict(df_movies)
# probabilities = model.predict_proba(df_movies)
# ```

# %%
if STORE_LOCALLY:
    model = joblib.load(MODEL_PATH)
    sample = X_test.head(5)
    reloaded_probabilities = model.predict_proba(sample)
    expected_probabilities = pipeline_best_model.predict_proba(sample)
    np.testing.assert_allclose(reloaded_probabilities, expected_probabilities, atol=1e-6)
    print("Scores :", model.predict(sample))
    print("Rechargement vérifié.")
