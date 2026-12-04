"""AWS S3 and CloudWatch helper utilities."""

from pathlib import Path
from typing import Optional
import logging

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from src.config import AWS_REGION, CLOUDWATCH_NAMESPACE

logger = logging.getLogger(__name__)


def get_s3_client(region: str = AWS_REGION):
    """Return a boto3 S3 client using IAM role or environment credentials."""
    return boto3.client("s3", region_name=region)


def upload_file_to_s3(
    local_path: Path, bucket: str, s3_key: str, region: str = AWS_REGION
) -> str:
    """Upload a single local file to s3://bucket/s3_key."""
    if not bucket:
        raise ValueError("S3_BUCKET is not set.")
    client = get_s3_client(region)
    client.upload_file(str(local_path), bucket, s3_key)
    uri = f"s3://{bucket}/{s3_key}"
    logger.info("Uploaded %s -> %s", local_path, uri)
    return uri


def download_file_from_s3(
    bucket: str, s3_key: str, local_path: Path, region: str = AWS_REGION
) -> Path:
    """Download s3://bucket/s3_key to local_path."""
    if not bucket:
        raise ValueError("S3_BUCKET is not set.")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client = get_s3_client(region)
    client.download_file(bucket, s3_key, str(local_path))
    logger.info("Downloaded s3://%s/%s -> %s", bucket, s3_key, local_path)
    return local_path


def upload_directory_to_s3(
    local_dir: Path, bucket: str, s3_prefix: str, region: str = AWS_REGION
) -> list[str]:
    """Recursively upload all files in local_dir to S3 under s3_prefix."""
    uris = []
    for path in local_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(local_dir).as_posix()
            s3_key = f"{s3_prefix.rstrip('/')}/{rel}"
            uris.append(upload_file_to_s3(path, bucket, s3_key, region))
    return uris


def put_cloudwatch_metric(
    metric_name: str,
    value: float,
    unit: str = "Milliseconds",
    model_name: Optional[str] = None,
    region: str = AWS_REGION,
) -> None:
    """Publish a custom CloudWatch metric if AWS credentials are available."""
    try:
        cw = boto3.client("cloudwatch", region_name=region)
        dimensions = []
        if model_name:
            dimensions.append({"Name": "SelectedModel", "Value": model_name})
        cw.put_metric_data(
            Namespace=CLOUDWATCH_NAMESPACE,
            MetricData=[
                {
                    "MetricName": metric_name,
                    "Dimensions": dimensions,
                    "Value": float(value),
                    "Unit": unit,
                }
            ],
        )
    except (BotoCoreError, ClientError) as exc:
        logger.debug("CloudWatch metric skipped: %s", exc)
