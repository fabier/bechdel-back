ML_COLUMNS = [
    "imdb_id",
    "tmdb_id",
    "original_title",
    "year",
    "release_date",
    "genres",
    "genre_principal",
    "genre_1",
    "genre_2",
    "genre_3",
    "duration",
    "description",
    "directors",
    "writers",
    "stars",
    "cast",
    "crew",
    "keywords",
    "country_origin",
    "productions",
    "localisation",
    "original_language",
    "poster_url",
    "imdb_mpa",
    "tmdb_popularity",
    "imdb_budget_usd",
    "tmdb_budget",
    "budget_mean",
    "gross_mean",
    "roi",
    "imdb_rating_mean",
    "imdb_votes_total",
    "tmdb_rating_mean",
    "tmdb_votes_total",
    "movielens_rating_mean",
    "movielens_votes_total",
    "rating_global",
    "votes_total",
    "bechdel_rating",
    "bechdel_pass",
    "dubious",
]

INTEGER_COLUMNS = [
    "tmdb_id",
    "year",
    "duration",
    "imdb_budget_usd",
    "tmdb_budget",
    "imdb_votes_total",
    "tmdb_votes_total",
    "movielens_votes_total",
    "votes_total",
    "bechdel_rating",
    "bechdel_pass",
    "dubious",
]

FLOAT_COLUMNS = [
    "tmdb_popularity",
    "budget_mean",
    "gross_mean",
    "roi",
    "imdb_rating_mean",
    "tmdb_rating_mean",
    "movielens_rating_mean",
    "rating_global",
]

FEATURE_TYPES = {
    "cast_count": "Int64",
    "cast_female_ratio": "Float64",
    "female_count_top5": "Int64",
    "lead_female": "Int64",
    "director_female_ratio": "Float64",
    "writer_female_ratio": "Float64",
    "female_count_top5_partial": "Int64",
    "unknown_count_top5": "Int64",
    "female_writer_count": "Int64",
    "unknown_writer_count": "Int64",
    "writer_count": "Int64",
}

# The enriched search catalog has the ML schema plus the search title.
MOVIE_COLUMNS = ML_COLUMNS.copy()
MOVIE_COLUMNS.insert(2, "title")

ML_TYPES = {column: "string" for column in ML_COLUMNS}
ML_TYPES.update(dict.fromkeys(INTEGER_COLUMNS, "Int64"))
ML_TYPES.update(dict.fromkeys(FLOAT_COLUMNS, "Float64"))
ML_TYPES["release_date"] = "datetime64[us]"
MOVIE_TYPES = {column: ML_TYPES.get(column, "string") for column in MOVIE_COLUMNS}
