from google.cloud import storage
from google.cloud.storage import Blob


def download_blob(bucket_name, source_blob_name, destination_file_name):
    """Downloads a blob from the bucket.

    Params:
    - bucket_name: str, name of the GCS bucket
    - source_blob_name: str, name of the blob in the bucket
    - destination_file_name: str, local path to save the downloaded file
    """
    storage_client = storage.Client()

    bucket = storage_client.bucket(bucket_name)

    # Construct a client side representation of a blob.
    # Note `Bucket.blob` differs from `Bucket.get_blob` as it doesn't retrieve
    # any content from Google Cloud Storage. As we don't need additional data,
    # using `Bucket.blob` is preferred here.
    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)


def most_recent_blob_from_filename(bucket_name, models_folder):
    storage_client = storage.Client()

    bucket = storage_client.bucket(bucket_name)

    # List all blobs matching the given models_folder
    blobs_list: list[Blob] = list(
        map(lambda x: x.name, list(bucket.list_blobs(prefix=models_folder)))
    )
    most_recent_blob = sorted(blobs_list, reverse=True)[0]
    return most_recent_blob
