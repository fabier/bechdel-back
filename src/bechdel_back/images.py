import requests
from PIL import Image
from io import BytesIO


def load_image(url):
    """Load a movie poster from its URL and return an RGB image."""

    if not isinstance(url, str) or not url.strip():
        return None

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        return Image.open(BytesIO(response.content)).convert("RGB")

    except (requests.RequestException, OSError):
        return None
