
import os

import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("AWS_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_DEFAULT_REGION"),
    )


def load_data_from_s3():
    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("S3_KEY")

    if not bucket or not key:
        raise ValueError("S3_BUCKET and S3_KEY must be configured")

    s3 = get_s3_client()

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    df = pd.read_csv(response["Body"])

    return df
