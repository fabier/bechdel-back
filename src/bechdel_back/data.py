import pandas as pd
import os

datasource = os.environ.get("DATA_SOURCE")
movie_imdbid_title_year_datasource = os.environ.get(
    "DATA_SOURCE_MOVIES_IMDBID_TITLE_YEAR"
)


def load_movies_dataset():
    """
    Loads the initial movies dataset

    By default, only a few columns are returned to be more explicit on what is expected as a result
    """
    if "movie_df" not in globals():
        global movie_df
        movie_df = pd.read_csv(movie_imdbid_title_year_datasource)
    return movie_df[
        [
            "imdb_id",
            "title",
            "original_title",
            "year",
            "bechdel_rating",
        ]
    ].copy()
