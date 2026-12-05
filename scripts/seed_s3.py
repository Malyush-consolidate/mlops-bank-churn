"""Populate the configured S3 bucket from the public source, without a local CSV."""
import os
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from botocore.exceptions import ClientError
from src.data import s3_client, s3_settings

DATASET_URL = "https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv"


def main():
    bucket, key = s3_settings()
    client = s3_client()
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"404", "NoSuchBucket", "NotFound"}:
            raise
        region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        options = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
        client.create_bucket(Bucket=bucket, **options)
    with urlopen(DATASET_URL, timeout=120) as response:
        payload = response.read()
    if b"CreditScore" not in payload.splitlines()[0] or b"Exited" not in payload.splitlines()[0]:
        raise ValueError("Unexpected dataset header")
    client.put_object(Bucket=bucket, Key=key, Body=payload, ContentType="text/csv")
    print(f"Uploaded {len(payload)} bytes to s3://{bucket}/{key}")


if __name__ == "__main__":
    main()
