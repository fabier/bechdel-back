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

def get_feature_by_imdbid(imdbid: int, feature: str, dataset: pd.DataFrame):
    """
    Returns the value of a given feature (column) for a specific imdbid
    """
    filtered = dataset.loc[dataset["imdbid"] == imdbid, feature]
    if filtered.empty or pd.isna(filtered.iloc[0]):
        return None
    val = filtered.iloc[0]
    if pd.api.types.is_number(val) and float(val).is_integer():
            return int(val)
    return val
