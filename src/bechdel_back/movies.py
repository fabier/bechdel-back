import pandas as pd


def findMoviesByTitle(movie_df: pd.DataFrame, title=""):
    result = movie_df[movie_df["title"].str.lower().str.contains(title.lower())][
        ["imdbid", "title", "year"]
    ]
    return result.to_dict("records")
