# To execute this load / create dataset script
# uv run python -m bechdel_back.datasets.create_search_by_title_dataset

import pandas as pd
import os
import kagglehub

# Download latest version
path = kagglehub.dataset_download(
    "raedaddala/100000-movies-100-years-of-data-rich-metadata"
)

print(f"Loading : {os.environ.get("DATA_SOURCE")} ...")
bechdel_movies_df = pd.read_csv(os.environ.get("DATA_SOURCE"))

print(f"Loading : {path}/imdb_movies_1920_2026.csv ...")
movie_df_with_title_imbd_id_year = pd.read_csv(f"{path}/imdb_movies_1920_2026.csv")
movie_df_with_title_imbd_id_year = movie_df_with_title_imbd_id_year[
    [
        "imdb_id",
        "title",
        "original_title",
        "release_year",
    ]
]
movie_df_with_title_imbd_id_year["year"] = movie_df_with_title_imbd_id_year[
    "release_year"
].astype("Int64")

movie_df_with_title_imbd_id_year = movie_df_with_title_imbd_id_year.drop(
    columns="release_year"
)

movies_df = pd.merge(
    left=movie_df_with_title_imbd_id_year,
    right=bechdel_movies_df,
    how="left",
    left_on="imdb_id",
    right_on="imdb_id",
    suffixes=["_imdb", "_bechdel"],
)[
    [
        "imdb_id",
        "title",
        "original_title_imdb",
        "year_imdb",
        "benchdel_ratings",
    ]
].copy()

movies_df = movies_df.rename(
    columns={
        "original_title_imdb": "original_title",
        "year_imdb": "year",
        "benchdel_ratings": "bechdel_rating",
    }
)

print(f"Creating file : raw_data/movies_by_title.csv")
movies_df.to_csv("raw_data/movies_by_title.csv")
