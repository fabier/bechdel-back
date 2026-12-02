"""Validate loaded datasets without modifying them."""

from .data import ML_TYPES, MOVIE_TYPES, FEATURE_TYPES


def validate_data(df, dataset="ml", add_features=False):
    """Return True for valid data, otherwise raise ValueError."""
    if dataset not in ("ml", "movies"):
        raise ValueError("Dataset must be 'ml' or 'movies'.")
    if dataset == "movies" and add_features:
        raise ValueError("Features are only available for the ML dataset.")
    schema = dict(ML_TYPES if dataset == "ml" else MOVIE_TYPES)
    if add_features:
        schema.update(FEATURE_TYPES)
    if df.empty:
        raise ValueError("The dataset is empty.")
    if list(df.columns) != list(schema):
        raise ValueError("Unexpected column names or column order.")
    wrong_types = [c for c, t in schema.items() if str(df[c].dtype) != t]
    if wrong_types:
        raise ValueError(f"Invalid column types: {wrong_types}")
    required = ["imdb_id", "year", "original_title"] if dataset == "ml" else ["imdb_id", "title", "year"]
    if df[required].isna().any().any():
        raise ValueError("Missing required values.")
    if not df["imdb_id"].str.fullmatch(r"tt\d{7,}").fillna(False).all():
        raise ValueError("Invalid IMDb identifiers.")
    if not df["bechdel_rating"].dropna().isin(range(4)).all():
        raise ValueError("Invalid Bechdel rating.")
    if dataset == "ml":
        if df[["bechdel_rating", "bechdel_pass", "dubious"]].isna().any().any():
            raise ValueError("Missing Bechdel annotations.")
        if not df["bechdel_pass"].eq(df["bechdel_rating"].eq(3).astype("Int64")).all():
            raise ValueError("Inconsistent Bechdel annotations.")
        if not df["dubious"].isin([0, 1]).all():
            raise ValueError("Invalid dubious values.")
        if df["original_language"].eq("enc").any():
            raise ValueError("Invalid language code: enc.")
    return True
