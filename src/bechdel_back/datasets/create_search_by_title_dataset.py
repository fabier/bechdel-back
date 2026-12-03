# To execute this load / create dataset script
# uv run python -m bechdel_back.datasets.create_search_by_title_dataset

import pandas as pd
import os
import kagglehub


def load_kaggle_dataset():
    path = kagglehub.dataset_download("raedaddala/100000-movies-100-years-of-data-rich-metadata")

    print(f"Loading : {path}/imdb_movies_1920_2026.csv ...")
    kaggle_movie_dataset = pd.read_csv(f"{path}/imdb_movies_1920_2026.csv")
    kaggle_movie_dataset = kaggle_movie_dataset[
        [
            "imdb_id",
            "title",
            "original_title",
            "release_year",
        ]
    ]
    kaggle_movie_dataset["year"] = kaggle_movie_dataset["release_year"].astype("Int64")
    kaggle_movie_dataset = kaggle_movie_dataset.drop(columns="release_year")
    return kaggle_movie_dataset[["imdb_id", "title", "original_title", "year"]]


def load_films_without_bechdel_clean_with_3genre():
    data_directory = os.environ.get("DATA_DIR")
    print(f"Loading : {f"{data_directory}/films_without_bechdel_clean_with_3genre.csv"} ...")
    films_without_bechdel_clean_with_3genre_df = pd.read_csv(
        f"{data_directory}/films_without_bechdel_clean_with_3genre.csv"
    )
    return films_without_bechdel_clean_with_3genre_df


def load_df_clean_with_3genre():
    data_directory = os.environ.get("DATA_DIR")
    print(f"Loading : {f"{data_directory}/df_clean_with_3genre.csv"} ...")
    df_clean_with_3genre_df = pd.read_csv(f"{data_directory}/df_clean_with_3genre.csv")
    return df_clean_with_3genre_df


def load_poster_url_df():
    full_df = pd.concat([load_films_without_bechdel_clean_with_3genre(), load_df_clean_with_3genre()])
    poster_url_df = full_df[["imdb_id", "poster_url", "benchdel_ratings"]]
    return poster_url_df


movie_df_with_title_imbd_id_year = load_kaggle_dataset()
poster_url_df = load_poster_url_df()

movies_df = (
    pd.merge(
        left=movie_df_with_title_imbd_id_year,
        right=poster_url_df,
        how="left",
        left_on="imdb_id",
        right_on="imdb_id",
        suffixes=["_imdb", "_bechdel"],
    )
    .rename(columns={"benchdel_ratings": "bechdel_rating"})
    .copy()
)

print(f"Creating file : raw_data/movies_by_title.csv")
movies_df.to_csv("raw_data/movies_by_title.csv", index=False)
