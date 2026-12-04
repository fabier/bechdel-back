"""Search the movie catalog and retrieve display metadata."""
import pandas as pd

from .utils import parse_list, extract_key, nullable_int

SEARCH_COLUMNS = ["imdb_id", "title", "original_title", "year", "bechdel_rating", "poster_url"]
DETAIL_COLUMNS = SEARCH_COLUMNS + ["description", "directors", "productions", "stars", "cast", "country_origin", "dubious", "rating_global"]


def find_movies_by_title(movies_df: pd.DataFrame, title="", limit=50, ranking=None):
    """Rank original-title matches before alternate-title matches; accept IMDb IDs."""
    query = title.strip().casefold()
    if not query:
        return movies_df.iloc[:0][SEARCH_COLUMNS]
    titles = movies_df["title"].str.casefold()
    originals = movies_df["original_title"].str.casefold()
    ids = movies_df["imdb_id"].str.casefold()
    id_match = ids.eq(query).fillna(False)
    original_match = originals.str.contains(query, regex=False, na=False)
    title_match = titles.str.contains(query, regex=False, na=False)
    mask = id_match | original_match | title_match
    result = movies_df.loc[mask, SEARCH_COLUMNS].copy()
    # Lower ranks indicate stronger matches; original titles take priority.
    result["_rank"] = 4
    result.loc[titles.eq(query).fillna(False) & mask, "_rank"] = 3
    result.loc[original_match & mask, "_rank"] = 2
    result.loc[originals.eq(query).fillna(False) & mask, "_rank"] = 1
    result.loc[id_match, "_rank"] = 0
    # Reuse the precomputed Bayesian ranking within each search priority.
    _, ranks, _ = ranking if ranking is not None else build_movie_ranking(movies_df)
    result["_movie_rank"] = result["imdb_id"].map(ranks)
    return (result.sort_values(["_rank", "_movie_rank", "original_title", "title", "imdb_id"],
                               na_position="last")
            .drop(columns=["_rank", "_movie_rank"]).head(limit))


def build_movie_ranking(dataset, prior_votes=1000):
    """Rank unique movies using a Bayesian weighted rating."""
    if prior_votes <= 0:
        raise ValueError("prior_votes must be positive.")
    rated = dataset[["imdb_id", "rating_global", "votes_total"]].copy()
    rated["rating_global"] = pd.to_numeric(rated["rating_global"], errors="coerce")
    rated["votes_total"] = pd.to_numeric(rated["votes_total"], errors="coerce")
    rated = rated[rated["rating_global"].between(0, 10)]
    # IMDb IDs are unique in the validated catalog.
    scores = rated.set_index("imdb_id")["rating_global"]
    eligible = rated[rated["votes_total"].gt(0)].set_index("imdb_id")
    votes = eligible["votes_total"]
    ratings = eligible["rating_global"]
    # Shrink ratings based on few votes toward the catalog mean.
    weighted = (votes * ratings + prior_votes * ratings.mean()) / (votes + prior_votes)
    ranks = weighted.rank(method="min", ascending=False).astype(int)
    return scores.to_dict(), ranks.to_dict(), len(ranks)


def get_movie_by_imdb_id(imdb_id, dataset):
    """Return the unique movie row, or None if the ID is unknown."""
    rows = dataset.loc[dataset["imdb_id"] == imdb_id]
    return None if rows.empty else rows.iloc[0]


def get_feature_by_imdb_id(imdb_id: str, feature: str, dataset: pd.DataFrame):
    """Return a single movie feature; retain compatibility with notebooks."""
    movie = get_movie_by_imdb_id(imdb_id, dataset)
    if movie is None:
        return None
    value = movie[feature]
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def get_top5_cast(movie):
    """Return up to five actors in billing order, supplemented by stars."""
    cast = [item for item in parse_list(movie.cast)
            if isinstance(item, dict) and item.get("name")]

    def billing_order(actor):
        try:
            return int(actor.get("order"))
        except (ValueError, TypeError):
            return 999999

    cast.sort(key=billing_order)
    names = extract_key(cast, "name") + extract_key(movie.stars, "name")
    return list(dict.fromkeys(names))[:5]


def get_movie_details(imdb_id, dataset, ranking=None):
    """Return display metadata and the recorded Bechdel score."""
    movie = get_movie_by_imdb_id(imdb_id, dataset)
    if movie is None:
        return None

    def value(column):
        # Pandas missing values must become JSON null.
        v = movie[column]
        return None if pd.isna(v) else v

    scores, ranks, total = ranking if ranking is not None else build_movie_ranking(dataset)
    return {
        "rating_global": float(scores[imdb_id]) if imdb_id in scores else None,
        "movie_rank": int(ranks[imdb_id]) if imdb_id in ranks else None,
        "ranked_movies_total": total,
        "imdb_id": imdb_id,
        "title": value("title"),
        "original_title": value("original_title"),
        "year": nullable_int(movie.year),
        "poster_url": value("poster_url"),
        "description": value("description"),
        "directors": extract_key(movie.directors, "name"),
        "productions": extract_key(movie.productions, "name"),
        "top5_cast": get_top5_cast(movie),
        "country_origin": extract_key(movie.country_origin, "name"),
        "bechdel_rating": nullable_int(movie.bechdel_rating),
        "dubious": nullable_int(movie.dubious),
    }
