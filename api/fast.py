from fastapi import FastAPI, Response
from typing import Optional
from bechdel_back import data, movies
import pandas as pd
from bechdel_back.predict import load_model, predict
import os

app = FastAPI()
MODEL_PATH = os.environ.get("MODEL_PATH")

# Loading dataset and model
df_movies = data.load_movies_dataset()
df_model = data.load_ml_dataset(True)
model = load_model(MODEL_PATH)


@app.get("/")
def root():
    return {"message": "Bechdel API is running"}


@app.get("/predict")
def predict_endpoint(imdb_id: Optional[str] = None):
    # Get the appropriate features for prediction and real bechdel score
    if imdb_id is not None:
        feature_list = [
            "year",
            "imdb_votes_total",
            "imdb_rating_mean",
            "tmdb_votes_total",
            "tmdb_rating_mean",
            "cast_count",
            "cast_female_ratio",
            "female_count_top5",
            "lead_female",
            "director_female_ratio",
            "writer_female_ratio",
        ]
        X_features = movies.get_features_by_imdb_id(imdb_id, feature_list, df_model)
        bechdel_real_score = movies.get_feature_by_imdb_id(imdb_id, "bechdel_rating", df_model)
    else:
        return "Error : No imdb_id was indicated"

    # Make prediction with the features
    if X_features is not None and len(X_features) > 0:
        prediction, probability = predict(model, X_features)
        return {
            "bechdel_score_predicted": int(prediction[0]),
            "probability_prediction": float(probability[0]),
            "bechdel_real_score": bechdel_real_score,
        }
    else:
        return f"Error : imdb_id [{imdb_id}] not found"


@app.get("/findMoviesByTitle")
def find_movies_by_title(title: str):
    movies_filtered = movies.find_movies_by_title(movies_df=df_movies, title=title)
    return Response(content=movies_filtered.to_json(orient="records"), media_type="application/json")
