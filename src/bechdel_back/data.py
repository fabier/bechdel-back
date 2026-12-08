import pandas as pd
import os
from bechdel_back.features import add_features as generate_features
from bechdel_back.validate import validate_data
from bechdel_back import constants

DATASOURCE = os.environ.get("DATA_SOURCE")
MOVIE_IMDBID_TITLE_YEAR_DATASOURCE = os.environ.get("DATA_SOURCE_MOVIES_IMDBID_TITLE_YEAR")


ML_COLUMNS = [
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
    "bechdel_rating",
    "bechdel_pass",
    "dubious",
]

INTEGER_COLUMNS = [
    "tmdb_id",
    "year",
    "duration",
    "imdb_budget_usd",
    "tmdb_budget",
    "imdb_votes_total",
    "tmdb_votes_total",
    "movielens_votes_total",
    "votes_total",
    "bechdel_rating",
    "bechdel_pass",
    "dubious",
]

FLOAT_COLUMNS = [
    "tmdb_popularity",
    "budget_mean",
    "gross_mean",
    "roi",
    "imdb_rating_mean",
    "tmdb_rating_mean",
    "movielens_rating_mean",
    "rating_global",
]

FEATURE_TYPES = {
    "cast_count": "Int64",
    "cast_female_ratio": "Float64",
    "female_count_top5": "Int64",
    "lead_female": "Int64",
    "director_female_ratio": "Float64",
    "writer_female_ratio": "Float64",
    "female_count_top5_partial": "Int64",
    "unknown_count_top5": "Int64",
    "female_writer_count": "Int64",
    "unknown_writer_count": "Int64",
    "writer_count": "Int64",
}

# The enriched search catalog has the ML schema plus the search title.
MOVIE_COLUMNS = ML_COLUMNS.copy()
MOVIE_COLUMNS.insert(2, "title")

ML_TYPES = {column: "string" for column in ML_COLUMNS}
ML_TYPES.update(dict.fromkeys(INTEGER_COLUMNS, "Int64"))
ML_TYPES.update(dict.fromkeys(FLOAT_COLUMNS, "Float64"))
ML_TYPES["release_date"] = "datetime64[us]"
MOVIE_TYPES = {column: ML_TYPES.get(column, "string") for column in MOVIE_COLUMNS}


def _read_dataset(source):
    if not source:
        raise ValueError("Missing dataset source in environment variables.")
    df = pd.read_csv(source, encoding="utf-8-sig", dtype="string")
    df = df.rename(columns={
        "imdbid": "imdb_id",
        "benchdel_ratings": "bechdel_rating",
        "benchdel_rating": "bechdel_rating",
        "bechdel_ratings": "bechdel_rating",
        "bechdelRating": "bechdel_rating",
        "benchdel_pass": "bechdel_pass",
    })
    if not df.columns.is_unique:
        raise ValueError("Duplicate column names after renaming.")
    return df


def _format_dataset(df, schema):
    missing = set(schema) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[list(schema)].copy()
    for column, dtype in schema.items():
        if dtype.startswith("datetime64"):
            df[column] = pd.to_datetime(df[column], format="mixed", errors="raise").astype(dtype)
        elif dtype in ("Int64", "Float64"):
            df[column] = pd.to_numeric(df[column], errors="raise").astype(dtype)
        else:
            df[column] = df[column].astype(dtype)
    df = df.dropna(subset=["year"]).reset_index(drop=True)
    df["imdb_id"] = df["imdb_id"].str.strip().str.replace(
        r"^(\d+)$", r"tt\1", regex=True
    ).str.replace(r"^tt(\d+)$", lambda m: "tt" + m.group(1).zfill(7), regex=True)
    df["original_language"] = df["original_language"].replace("enc", "en")
    # Preserve missing scores; never turn an unrated movie into a failed test.
    expected = df["bechdel_rating"].eq(3).astype("Int64")
    df["bechdel_pass"] = df["bechdel_pass"].combine_first(expected)
    return df


def load_ml_dataset(add_features=False):
    """Return only rated movies, with a fixed schema and optional features."""
    df = _read_dataset(os.environ.get("DATA_SOURCE"))
    if "bechdel_rating" not in df:
        raise ValueError("Missing column: bechdel_rating")
    df = df.dropna(subset=["bechdel_rating"])
    df = _format_dataset(df, constants.ML_TYPES)

    validate_data(df)
    if add_features:

        df = generate_features(df).astype(constants.FEATURE_TYPES)
        validate_data(df, add_features=True)
    return df


def load_movies_dataset():
    """Return the complete enriched catalog, including unrated movies and alternate titles."""
    df = _read_dataset(os.environ.get("DATA_SOURCE_MOVIES_IMDBID_TITLE_YEAR"))
    df = _format_dataset(df, constants.MOVIE_TYPES)

    validate_data(df, dataset="movies")
    return df


load_data = load_ml_dataset
