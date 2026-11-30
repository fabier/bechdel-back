from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def root():
    return {"message": "Bechdel API is running"}
