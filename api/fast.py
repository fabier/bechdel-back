"""Movie search, movie details and Bechdel prediction API."""

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Response, Query
from bechdel_back import data, movies
from bechdel_back.utils import nullable_int
from bechdel_back.predict import load_model, predict, prepare_model_input

app = FastAPI()

# Load the validate catalog once, retaining all inference features.
df = data.load_movies_dataset()
ranking = movies.build_movie_ranking(df)


@lru_cache(maxsize=1)
def get_model():
    """Load the trained model on demand and reuse it for later requests."""
    return load_model(os.environ.get("MODEL_PATH"))


@app.get("/")
def root():
    return {"message": "Bechdel API is running"}


@app.get("/findMoviesByTitle")
def find_movies_by_title(title: str, limit: int = Query(default=50, ge=1, le=500)):
    """Return matching titles or IMDb IDs, with a configurable result limit."""
    result = movies.find_movies_by_title(df, title, limit, ranking)
    return Response(content=result.to_json(orient="records"), media_type="application/json")


@app.get("/movie/{imdb_id}")
def movie_details(imdb_id: str):
    """Return movie metadata and its known Bechdel score."""
    result = movies.get_movie_details(imdb_id, df, ranking)
    if result is None:
        raise HTTPException(status_code=404, detail="Movie not found.")
    return result


@app.get("/predict")
def predict_endpoint(imdb_id: str):
    """Predict a Bechdel score from the complete movie record."""
    movie = movies.get_movie_by_imdb_id(imdb_id, df)
    if movie is None:
        raise HTTPException(status_code=404, detail="Movie not found.")

    model = get_model()
    # Preserve the original column types in a single-row DataFrame.
    inputs = df.loc[[movie.name]].copy()
    try:
        inputs = prepare_model_input(model, inputs)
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
        "bechdel_real_score": nullable_int(movie.bechdel_rating),
    }
