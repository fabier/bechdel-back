import json
import ast
import numpy as np
import pandas as pd
from bechdel_back.utils_for_embeddings import create_embeddings_from_corpus


def parse_credits(value):
    """Reads JSON credits without modifying the original data."""
    if isinstance(value, list):
        records = value
    elif isinstance(value, str):
        try:
            records = json.loads(value)
        except (ValueError, TypeError):
            try:
                records = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return []
    else:
        return []
    return [x for x in records if isinstance(x, dict)] if isinstance(records, list) else []


def gender(person):
    # TMDB : 1 = female, 2 = male, 0 = unkwon.
    return str(person.get("gender"))


def unique_people(records):
    people = {}
    for i, person in enumerate(records):
        ident = person.get("id")
        name = str(person.get("name") or "").strip().casefold()
        key = ("id", str(ident)) if ident not in (None, "", 0) else (
            ("name", name) if name else ("row", i)
        )
        if key not in people or (gender(people[key]) not in {"1", "2"} and gender(person) in {"1", "2"}):
            people[key] = person
    return list(people.values())


def female_ratio(records):
    known = [gender(p) for p in records if gender(p) in {"1", "2"}]
    return known.count("1") / len(known) if known else np.nan


def cast_order(person):
    try:
        order = float(person.get("order"))
        return order if np.isfinite(order) else float("inf")
    except (ValueError, TypeError):
        return float("inf")

def cast_features(value):
    cast = unique_people(sorted(parse_credits(value), key=cast_order))
    top5 = cast[:5]
    top5_count = (
        sum(gender(p) == "1" for p in top5)
        if top5 and all(gender(p) in {"1", "2"} for p in top5)
        else np.nan
    )
    lead = gender(cast[0]) if cast else None
    female_count_partial = sum(gender(p) == "1" for p in top5)
    unknown_count = 5 - sum(gender(p) in {"1", "2", "3"} for p in top5)
    return {
        "cast_count": len(cast) if cast else np.nan,
        "cast_female_ratio": female_ratio(cast),
        "female_count_top5": top5_count,
        "lead_female": int(lead == "1") if lead in {"1", "2"} else np.nan,
        "female_count_top5_partial": female_count_partial,
        "unknown_count_top5": unknown_count,
    }


def crew_features(value):
    crew = parse_credits(value)
    directors = unique_people([
        p for p in crew if str(p.get("job", "")).strip().casefold() == "director"
    ])
    writing_jobs = {"writer",
                    "screenplay",
                    "story",
                    "teleplay",
                    "screenstory",
                    "dialogue",
                    "co-writer"}
    writers = unique_people([
        p for p in crew if str(p.get("job", "")).strip().casefold() in writing_jobs
    ])
    all_writers = unique_people([
        p for p in crew if str(p.get("department", "")).strip().casefold() == "writing"
    ])

    female_writer_count = sum(gender(p) == "1" for p in all_writers)
    unknown_writer_count = sum(gender(p) not in {"1", "2", "3"} for p in all_writers)
    writer_count = len(all_writers)
    return {
        "director_female_ratio": female_ratio(directors),
        "writer_female_ratio": female_ratio(writers),
        "female_writer_count": female_writer_count,
        "unknown_writer_count": unknown_writer_count,
        "writer_count": writer_count,
    }


FEATURES = [
    "cast_count",
    "cast_female_ratio",
    "female_count_top5",
    "lead_female",
    "director_female_ratio",
    "writer_female_ratio",
    "female_count_top5_partial",
    "unknown_count_top5",
    "female_writer_count",
    "unknown_writer_count",
    "writer_count"
]


def create_genres_vectorized_dataframe(df):
    genres_embedding = create_embeddings_from_corpus(df, "genres", vector_size=3, window=10)
    genres_embedding_df = pd.DataFrame(genres_embedding, index=df.index)
    genres_embedding_df = genres_embedding_df.rename(columns=lambda position: f"genre_encoding_{position}")
    return genres_embedding_df


def create_keywords_vectorized_dataframe(df):
    keywords_embedding = create_embeddings_from_corpus(df, "keywords", vector_size=5, window=10)
    keywords_embedding_df = pd.DataFrame(keywords_embedding, index=df.index)
    keywords_embedding_df = keywords_embedding_df.rename(columns=lambda position: f"keyword_encoding_{position}")
    return keywords_embedding_df


def add_features(df, add_embeddings=False):
    """Return a copy of ``df`` augmented with cast and crew features.

    Optionally add vector embeddings for genres and keywords when
    ``add_embeddings`` is true.

    Args:
        df: DataFrame containing ``cast`` and ``crew`` columns.
        add_embeddings: Whether to add genre and keyword embeddings.

    Returns:
        A new DataFrame containing the original data and generated features.

    Raises:
        ValueError: If required columns are missing or feature columns already
            exist in the input DataFrame.
    """
    required = {"cast", "crew"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns : {sorted(missing)}")
    if set(FEATURES).intersection(df.columns):
        raise ValueError("New features already exist in the DataFrame.")
    rows = [{**cast_features(cast), **crew_features(crew)} for cast, crew in zip(df["cast"], df["crew"])]
    extra = pd.DataFrame(rows, index=df.index, columns=FEATURES)
    if add_embeddings:
        genres_df = create_genres_vectorized_dataframe(df)
        keywords_df = create_keywords_vectorized_dataframe(df)
        return pd.concat([df.copy(deep=True), extra, genres_df, keywords_df], axis=1)
    else:
        return pd.concat([df.copy(deep=True), extra], axis=1)
