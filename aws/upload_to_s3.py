"""Convenience CLI to upload raw RouterBench dataset and artifacts to Amazon S3."""

import argparse
import logging

from src.config import (
    ARTIFACTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_PKL_FILENAME,
    RAW_PKL_PATH,
    S3_ARTIFACTS_PREFIX,
    S3_BUCKET,
    S3_PROCESSED_PREFIX,
    S3_RAW_PREFIX,
)
from src.s3_utils import upload_directory_to_s3, upload_file_to_s3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Upload dataset & artifacts to S3.")
    parser.add_argument("--bucket", default=S3_BUCKET, help="Target S3 bucket name")
    parser.add_argument("--raw", action="store_true", help="Upload raw routerbench_0shot.pkl")
    parser.add_argument("--processed", action="store_true", help="Upload processed splits")
    parser.add_argument("--artifacts", action="store_true", help="Upload trained models & plots")
    parser.add_argument("--all", action="store_true", help="Upload raw, processed, and artifacts")
    args = parser.parse_args()

    if not args.bucket:
        raise SystemExit("Error: pass --bucket <name> or set S3_BUCKET env var.")

    do_all = args.all or not (args.raw or args.processed or args.artifacts)

    if (do_all or args.raw) and RAW_PKL_PATH.exists():
        upload_file_to_s3(RAW_PKL_PATH, args.bucket, f"{S3_RAW_PREFIX}/{RAW_PKL_FILENAME}")

    if (do_all or args.processed) and PROCESSED_DATA_DIR.exists():
        upload_directory_to_s3(PROCESSED_DATA_DIR, args.bucket, S3_PROCESSED_PREFIX)

    if (do_all or args.artifacts) and ARTIFACTS_DIR.exists():
        upload_directory_to_s3(ARTIFACTS_DIR, args.bucket, S3_ARTIFACTS_PREFIX)


if __name__ == "__main__":
    main()
