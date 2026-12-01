from fastapi import FastAPI
from bechdel_back import data, movies

app = FastAPI()


@app.get("/")
def root():
    return {"message": "Bechdel API is running"}


@app.get("/predict")
def predict():
    return {"bechdel_score": 3}


@app.get("/findMoviesByTitle")
def find_movies_by_title(title: str):
    movies_dataset = data.load_movies_dataset()
    movies_filtered = movies.find_movies_by_title(movies_df=movies_dataset, title=title)
    return movies_filtered
