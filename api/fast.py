"""Movie search, movie details and Bechdel prediction API."""
import os
from functools import lru_cache
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from bechdel_back import data, movies
from bechdel_back.predict import load_model, predict, prepare_model_input

app = FastAPI()

# Keep all catalog fields for inference, including cast, crew, ratings and votes.
df = data.load_movies_dataset()
ranking = movies.build_movie_ranking(df)

MODEL_PATH = os.environ.get("MODEL_PATH")

# Loading dataset and model
df_movies = data.load_movies_dataset()
df_model = data.load_ml_dataset(True)
model = load_model(MODEL_PATH)


@app.get("/")
def root():
    return {"message": "Bechdel API is running"}


@app.get("/findMoviesByTitle")
def find_movies_by_title(title: str):
    movies_filtered = movies.find_movies_by_title(movies_df=df_movies, title=title)
    return Response(content=movies_filtered.to_json(orient="records"), media_type="application/json")


@app.get("/movie/{imdb_id}")
def movie_details(imdb_id: str):
    result = movies.get_movie_details(imdb_id, df, ranking)
    if result is None:
        raise HTTPException(status_code=404, detail="Movie not found.")
    return result


@app.get("/predict")
def predict_endpoint(year: Optional[int] = None, imdb_id: Optional[str] = None):
    real_score = None
    if imdb_id is not None:
        rows = df.loc[df["imdb_id"] == imdb_id]
        if rows.empty:
            raise HTTPException(status_code=404, detail="Movie not found.")
        real_score = movies.get_feature_by_imdb_id(imdb_id, "bechdel_rating", rows)
        # Prefer the most complete record for prediction.
        inputs = rows.loc[[rows.notna().sum(axis=1).idxmax()]].copy()
    elif year is not None:
        inputs = pd.DataFrame({"year": [year]})
    else:
        raise HTTPException(status_code=400, detail="Provide a movie IMDb ID or a release year.")
    try:
        inputs = prepare_model_input(model, inputs)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    try:
        prediction, probability = predict(model, inputs)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Model cannot process this movie: {error}") from error
    score = int(prediction[0])
    confidence = float(probability[0])
    if score not in range(4) or not 0 <= confidence <= 1:
        raise HTTPException(status_code=500, detail="Invalid model output.")
    return {
        "bechdel_score_predicted": score,
        "probability_prediction": confidence,
        "bechdel_real_score": real_score,
    }
