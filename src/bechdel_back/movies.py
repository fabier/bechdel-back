import pandas as pd


def find_movies_by_title(movies_df: pd.DataFrame, title=""):
    """
    Returns a list of movies matching the given title
    The result is a list of objects containing "imdbid", "title" and "year"
    """

    result = movies_df[movies_df["title"].str.lower().str.contains(title.lower())][
        ["imdb_id", "title", "year"]
    ].rename(columns={"imdb_id": "imdbid"})
    return result.to_dict("records")
