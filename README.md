# bechdel-back
Backend, notebooks and data analysis for Bechdel project @ lewagon

## Prerequisites
````sh
source .venv/bin/activate
uv sync
````

### Environment variables
**If it doesn't exist yet** create a .env file based on .env.sample file using this command
````sh
cp .env.sample .env
````

**If it doesn't exist yet** create a .envrc file based on .envrc.sample file using this command
````sh
cp .envrc.sample .envrc
````

## Quickstart

````sh
make build-docker-local
make docker-run
````
Then browse to http://localhost:8001 and it should display a html page

OR

````sh
make run-api
````
Then browse to http://localhost:8000 and it should display a html page

## Bechdel prediction

### Prediction API
Prediction API is available at ``http://127.0.0.1:8000/predict``

Result is output as follows :
```json
{
  "bechdel_score": 3
}
```
Given that the ``bechdel_score`` can be a value from 0 to 3 inclusive
```code
0 : No test pass
1 : "At least two named women in it" pass
2 : "Who talk to each other" pass
3 : "About something besides a man" pass, indicating the bechdel is fully passing
```

## How to deploy a new version
### First, check that your local version is running as expected
This is really important !
```sh
make build-docker-local
make docker-run
```
And check the following urls
* http://localhost:8001
* http://localhost:8001/predict

### Create a docker for production and deploy it to google cloud

#### Init
Please before deploying, check that the following command returns "bechdel"
```sh
gcloud config get project
```
if not, then type :
```sh
gcloud config set project bechdel
```
if you experience permission issues, ask for permission to the owner

#### Build and deploy image to production
Ensure that there is a ``production.env`` file with the correct values at the root of the project

```sh
make docker-build-cloud
make docker-push
make docker-deploy
```

### Feature Engineering

The `features.py` module creates six targeted numerical features from the structured `cast` and `crew` columns. It returns a new DataFrame without modifying the input DataFrame or writing any files.

```python
import pandas as pd
from features import add_features

df = pd.read_csv("data/df_clean_genres19.csv")
df_features = add_features(df)
df_features.head()
```

### Movie Poster Loading

```python
from images import load_image

movie = df_clean[df_clean["original_title"] == "Interstellar"].iloc[0]

image = load_image(movie["poster_url"])

display(image)
```

## How to deploy a new model to the cloud
- First, check that
```sh
echo $BUCKET_NAME
```
returns domething like ``bechdel...``

- Then store your model in ``models`` directory, with a filename like ``<typeof_my_model>-YYYYMMDD-HHMM.joblib``
- Then launch this command

```sh
gcloud storage cp models/<typeof_my_model>-YYYYMMDD-HHMM.joblib gs://$BUCKET_NAME/models
```

- To use your model, change ``api/fast.py`` file load your model from the cloud


### Machine learning dataset

```python
from bechdel_back.data import load_ml_dataset
from bechdel_back.validate import validate_data

df = load_ml_dataset()
validate_data(df)

df_features = load_ml_dataset(add_features=True)
validate_data(df_features, add_features=True)
```

### Movie search dataset

```python
from bechdel_back.data import load_movies_dataset

movies = load_movies_dataset()
validate_data(movies, dataset="movies")
```
