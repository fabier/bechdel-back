"""Search the movie catalog and retrieve display metadata."""
import ast
import json
import pandas as pd

SEARCH_COLUMNS = ["imdb_id", "title", "original_title", "year", "bechdel_rating", "poster_url"]
DETAIL_COLUMNS = SEARCH_COLUMNS + ["description", "directors", "productions", "stars", "cast", "country_origin", "dubious", "rating_global"]


def find_movies_by_title(movies_df: pd.DataFrame, title=""):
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
    result["_rank"] = 4
    result.loc[titles.eq(query).fillna(False) & mask, "_rank"] = 3
    result.loc[original_match & mask, "_rank"] = 2
    result.loc[originals.eq(query).fillna(False) & mask, "_rank"] = 1
    result.loc[id_match, "_rank"] = 0
    return (result.sort_values(["_rank", "original_title", "title", "year", "imdb_id"])
            .drop(columns="_rank").drop_duplicates(["imdb_id", "title"]).head(50))


def build_movie_ranking(dataset, prior_votes=1000):
    """Rank unique movies using a Bayesian weighted rating."""
    if prior_votes <= 0:
        raise ValueError("prior_votes must be positive.")
    rated = dataset[["imdb_id", "rating_global", "votes_total"]].copy()
    rated["rating_global"] = pd.to_numeric(rated["rating_global"], errors="coerce")
    rated["votes_total"] = pd.to_numeric(rated["votes_total"], errors="coerce")
    rated = rated[rated["rating_global"].between(0, 10)]
    rated = rated.sort_values("votes_total", ascending=False, na_position="last")
    rated = rated.dropna(subset=["imdb_id"]).drop_duplicates("imdb_id")
    scores = rated.set_index("imdb_id")["rating_global"]
    eligible = rated[rated["votes_total"].gt(0)].set_index("imdb_id")
    votes = eligible["votes_total"]
    ratings = eligible["rating_global"]
    weighted = (votes * ratings + prior_votes * ratings.mean()) / (votes + prior_votes)
    ranks = weighted.rank(method="min", ascending=False).astype(int)
    return scores.to_dict(), ranks.to_dict(), len(ranks)


def get_feature_by_imdb_id(imdb_id: str, feature: str, dataset: pd.DataFrame):
    values = dataset.loc[dataset["imdb_id"] == imdb_id, feature].dropna()
    if values.empty:
        return None
    value = values.iloc[0]
    if pd.api.types.is_number(value) and float(value).is_integer():
        return int(value)
    return value


def parse_list(value):
    """Read JSON or Python list strings, including legacy comma-separated names."""
    if not isinstance(value, str) or not value.strip():
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError, TypeError):
            pass
    return [part.strip() for part in value.split(",") if part.strip()]


def extract_names(value):
    names = [item.get("name") if isinstance(item, dict) else item for item in parse_list(value)]
    return list(dict.fromkeys(name for name in names if isinstance(name, str) and name.strip()))


def get_movie_details(imdb_id, dataset, ranking=None):
    rows = dataset.loc[dataset["imdb_id"] == imdb_id]
    if rows.empty:
        return None
    # Prefer the most complete record, without losing a known score in an alternate title row.
    movie = rows.loc[rows.notna().sum(axis=1).idxmax()]
    def value(column):
        v = movie[column]
        return None if pd.isna(v) else v
    cast = [item for item in parse_list(value("cast")) if isinstance(item, dict) and item.get("name")]
    def billing(item):
        try:
            return int(item.get("order"))
        except (ValueError, TypeError):
            return 999999
    cast.sort(key=billing)
    names = list(dict.fromkeys(item["name"] for item in cast))
    names = list(dict.fromkeys(names + extract_names(value("stars"))))[:5]
    scores, ranks, total = ranking if ranking is not None else build_movie_ranking(dataset)
    return {
        "rating_global": float(scores[imdb_id]) if imdb_id in scores else None,
        "movie_rank": int(ranks[imdb_id]) if imdb_id in ranks else None,
        "ranked_movies_total": total,
        "imdb_id": imdb_id,
        "title": value("title"),
        "original_title": value("original_title"),
        "year": int(value("year")),
        "poster_url": value("poster_url"),
        "description": value("description"),
        "directors": extract_names(value("directors")),
        "productions": extract_names(value("productions")),
        "top5_cast": names,
        "country_origin": extract_names(value("country_origin")),
        "bechdel_rating": get_feature_by_imdb_id(imdb_id, "bechdel_rating", rows),
        "dubious": get_feature_by_imdb_id(imdb_id, "dubious", rows),
    }
