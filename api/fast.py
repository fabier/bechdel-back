from fastapi import FastAPI
from bechdel_back import data, movies
import pandas as pd
from bechdel_back.predict import load_model, predict
import os

app = FastAPI()
MODEL_PATH = os.environ.get('MODEL_PATH')

@app.get("/")
def root():
    return {"message": "Bechdel API is running"}


@app.get("/predict")
def predict_endpoint(year: int):
    model = load_model(MODEL_PATH)
    data = pd.DataFrame({'year': [year]})
    prediction, probability = predict(model, data)
    return {
        'Bechdel score': str(prediction[0]),
        'probability': float(probability[0])
    }

@app.get("/findMoviesByTitle")
def find_movies_by_title(title: str):
    movies_dataset = data.load_movies_dataset()
    movies_filtered = movies.find_movies_by_title(movies_df=movies_dataset, title=title)
    return movies_filtered
