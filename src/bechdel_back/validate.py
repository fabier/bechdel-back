"""Validate loaded datasets without modifying them."""

from bechdel_back import constants


def validate_data(df, dataset="ml", add_features=False):
    """Return True for valid data, otherwise raise ValueError."""
    if dataset not in ("ml", "movies"):
        raise ValueError("Dataset must be 'ml' or 'movies'.")
    if dataset == "movies" and add_features:
        raise ValueError("Features are only available for the ML dataset.")
    schema = dict(constants.ML_TYPES if dataset == "ml" else constants.MOVIE_TYPES)
    if add_features:
        schema.update(constants.FEATURE_TYPES)
    if df.empty:
        raise ValueError("The dataset is empty.")
    if set(schema) in set(df.columns):
        raise ValueError(f"Missing expected column names. \
                Expected : at least {list(schema)}, got {list(df.columns)}")
    wrong_types = [c for c, t in schema.items() if str(df[c].dtype) != t]
    if wrong_types:
        raise ValueError(f"Invalid column types: {wrong_types}")
    required = ["imdb_id", "year", "original_title"]
    if dataset == "movies":
        required.append("title")
    if df[required].isna().any().any():
        raise ValueError("Missing required values.")
    if not df["imdb_id"].str.fullmatch(r"tt\d{7,}").fillna(False).all():
        raise ValueError("Invalid IMDb identifiers.")
    # Enforce one row per movie before search, ranking and inference.
    if df["imdb_id"].duplicated().any():
        raise ValueError("Duplicate IMDb identifiers found in the dataset.")
    if not df.index.is_unique:
        raise ValueError("Duplicate dataframe index values.")
    scores = df["bechdel_rating"]
    if not scores.dropna().isin(range(4)).all():
        raise ValueError("Invalid Bechdel rating.")
    if dataset == "ml" and scores.isna().any():
        raise ValueError("The ML dataset must contain only rated movies.")
    rated = scores.notna()
    if (
        df.loc[rated, "bechdel_pass"].isna().any()
        or not df.loc[rated, "bechdel_pass"].eq(scores[rated].eq(3).astype("Int64")).all()
    ):
        raise ValueError("Inconsistent Bechdel annotations.")
    if df.loc[~rated, "bechdel_pass"].notna().any():
        raise ValueError("Unrated movies must not have a pass/fail annotation.")
    if not df["dubious"].dropna().isin([0, 1]).all():
        raise ValueError("Invalid dubious values.")
    if df["original_language"].eq("enc").any():
        raise ValueError("Invalid language code: enc.")
    return True
