import pandas as pd


def find_movies_by_title(movies_df: pd.DataFrame, title=""):
    """
    Returns a list of movies matching the given title
    The result is a list of objects containing "imdb_id", "title" and "year"
    """

    result = movies_df[movies_df["title"].str.lower().str.contains(title.lower())][
        ["imdb_id", "title", "year", "bechdel_rating", "poster_url"]
    ]
    return result


def get_feature_by_imdb_id(imdb_id: str, feature: str, dataset: pd.DataFrame):
    """
    Returns the value of a given feature (column) for a specific imdb_id
    """
    filtered = dataset.loc[dataset["imdb_id"] == imdb_id, feature]
    if filtered.empty or pd.isna(filtered.iloc[0]):
        return None
    val = filtered.iloc[0]
    if pd.api.types.is_number(val) and float(val).is_integer():
        return int(val)
    return val


def get_features_by_imdb_id(imdb_id: str, features: list, dataset: pd.DataFrame):
    """
    Returns the value of a given feature (column) for a specific imdb_id
    """
    filtered = dataset[dataset["imdb_id"] == imdb_id]
    if len(filtered) == 0:
        return None
    return filtered[features]
