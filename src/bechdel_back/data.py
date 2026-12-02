import pandas as pd
import os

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
}

MOVIE_COLUMNS = ["imdb_id",
                 "title",
                 "original_title",
                 "year",
                 "bechdel_rating"]


ML_TYPES = {column: "string" for column in ML_COLUMNS}
ML_TYPES.update(dict.fromkeys(INTEGER_COLUMNS, "Int64"))
ML_TYPES.update(dict.fromkeys(FLOAT_COLUMNS, "Float64"))
ML_TYPES["release_date"] = "datetime64[us]"
MOVIE_TYPES = dict.fromkeys(MOVIE_COLUMNS, "string")
MOVIE_TYPES.update(year="Int64", bechdel_rating="Int64")




def _read_dataset(source):
    if not source:
        raise ValueError(f"Missing environment variable: {source}")
    df = pd.read_csv(source, encoding="utf-8-sig", dtype="string")
    df = df.rename(columns={"imdbid": "imdb_id", "benchdel_ratings": "bechdel_rating",
                            "bechdel_ratings": "bechdel_rating", "bechdelRating": "bechdel_rating"})
    if not df.columns.is_unique:
        raise ValueError("Duplicate column names after renaming.")
    return df


def _format_dataset(df, schema):
    missing = set(schema) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[list(schema)].copy()
    for column, dtype in schema.items():
        if dtype == "datetime64[s]":
            df[column] = pd.to_datetime(df[column], format="mixed", errors="raise")
        elif dtype in ("Int64", "Float64"):
            df[column] = pd.to_numeric(df[column], errors="raise").astype(dtype)
        else:
            df[column] = df[column].astype(dtype)
    # Keep IMDb identifiers as strings, including leading zeroes.

    # Remove movies with missing release years.
    df = df.dropna(subset=["year"]).reset_index(drop=True)
    df["imdb_id"] = df["imdb_id"].str.strip().str.replace(
        r"^(\d+)$", r"tt\1", regex=True
    )
    df["imdb_id"] = df["imdb_id"].str.replace(
        r"^tt(\d+)$", lambda m: "tt" + m.group(1).zfill(7), regex=True
    )
    return df


def load_ml_dataset(add_features=False):
    """Return the labeled dataset with a fixed schema and optional features."""
    df = _format_dataset(_read_dataset(DATASOURCE), ML_TYPES)
    df["original_language"] = df["original_language"].replace("enc", "en")
    if add_features:
        from .features import add_features as generate_features
        df = generate_features(df).astype(FEATURE_TYPES)
    return df


def load_movies_dataset():
    """Return the search catalog, preserving alternative titles and missing scores."""
    df = _read_dataset(MOVIE_IMDBID_TITLE_YEAR_DATASOURCE)
    return _format_dataset(df, MOVIE_TYPES)
    """
    Loads the initial movies dataset

    By default, only a few columns are returned to be more explicit on what is expected as a result
    """
    if "movie_df" not in globals():
        global movie_df
        movie_df = pd.read_csv(MOVIE_IMDBID_TITLE_YEAR_DATASOURCE)
    return movie_df[
        [
            "imdb_id",
            "title",
            "original_title",
            "year",
            "bechdel_rating",
            "poster_url",
        ]
    ].copy()
