import pandas as pd
import os

DATASOURCE = os.environ.get("DATA_SOURCE")
MOVIE_IMDBID_TITLE_YEAR_DATASOURCE = os.environ.get("DATA_SOURCE_MOVIES_IMDBID_TITLE_YEAR")


def load_ml_dataset():
    """
    Loads the initial machine learning dataset
    """
    if "ml_df" not in globals():
        global ml_df
        ml_df = pd.read_csv(DATASOURCE)
    return movie_df.copy()


def load_movies_dataset():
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
