#/bin/sh

echo "Give rights for ~/nltk_data"
mkdir -p ~/nltk_data
chmod -Rc go-w ~/nltk_data

echo "Start uvicorn server"
uv run uvicorn api.fast:app --host 0.0.0.0 --port 8080
