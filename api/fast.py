from fastapi import FastAPI, Response
from typing import Optional
from bechdel_back import data, movies
import pandas as pd
from bechdel_back.predict import load_model, predict
import os

app = FastAPI()
MODEL_PATH = os.environ.get('MODEL_PATH')

# Loading dataset and model
df = data.load_movies_dataset()
model = load_model(MODEL_PATH)

@app.get("/")
def root():
    return {"message": "Bechdel API is running"}

@app.get("/predict")
def predict_endpoint(year: Optional[int] = None, imdb_id: Optional[str] = None):
    # Get the appropriate features for prediction and real bechdel score
    if imdb_id is not None:
        target_year = movies.get_feature_by_imdb_id(imdb_id, "year", df)
        bechdel_real_score = movies.get_feature_by_imdb_id(
            imdb_id, "bechdel_rating", df
        )
    elif year is not None:
        target_year = year
        bechdel_real_score = None
    else:
        return 'Error : neither a year or imdbid was indicated'

    # Make prediction with the features : for now, just 'year'
    X_for_prediction = pd.DataFrame({'year': [target_year]})
    prediction, probability = predict(model, X_for_prediction)
    return {
            "bechdel_score_predicted": int(prediction[0]),
            "probability_prediction": float(probability[0]),
            "bechdel_real_score": bechdel_real_score
            }

@app.get("/findMoviesByTitle")
def find_movies_by_title(title: str):
    movies_dataset = data.load_movies_dataset()
    movies_filtered = movies.find_movies_by_title(movies_df=movies_dataset, title=title)
    return Response(content=movies_filtered.to_json(orient="records"), media_type="application/json")
