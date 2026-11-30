# bechdel-back
Backend, notebooks and data analysis for Bechdel project @ lewagon

## Prerequisites
````sh
uv sync
````

### Environment variables
**If it doesn't exist yet** create a .env file based on .env.sample file using this command
````sh
cp .env.sample .env
cp .env.sample .env
````

**If it doesn't exist yet** create a .envrc file based on .envrc.sample file using this command
````sh
cp .envrc.sample .envrc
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
make run-app
````
Then browse to http://localhost:8000 and it should display a html page
