from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def root():
    return {"message": "Bechdel API is running"}


@app.get("/predict")
def predict():
    return {"bechdel_score": 3}
