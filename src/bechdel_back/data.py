import pandas as pd
import os

datasource = os.environ.get("DATA_SOURCE")


def load_movies_dataset():
    """
    Loads the initial movies dataset

    By default, only a few columns are returned to be more explicit on what is expected as a result
    """
    if "movie_df" not in globals():
        global movie_df
        movie_df = pd.read_csv(datasource)
        movie_df["bechdel_id"] = movie_df["bechdel_id"].astype("int")
        movie_df["imdbid"] = movie_df["imdbid"].astype("int")
        movie_df["year"] = movie_df["year"].astype("int")
        movie_df["bechdelRating"] = movie_df["bechdelRating"].astype("Int64")
    return movie_df[
        [
            "bechdel_id",
            "imdbid",
            "title",
            "year",
            "bechdelRating",
        ]
    ].copy()
