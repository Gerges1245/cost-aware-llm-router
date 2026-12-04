"""Central configuration for the Cost-Aware LLM Query Router."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

RAW_PKL_FILENAME = "routerbench_0shot.pkl"
RAW_PKL_PATH = RAW_DATA_DIR / RAW_PKL_FILENAME

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# AWS configuration (override via environment variables on EC2)
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_RAW_PREFIX = "data/raw"
S3_PROCESSED_PREFIX = "data/processed"
S3_ARTIFACTS_PREFIX = "artifacts"
CLOUDWATCH_NAMESPACE = os.getenv("CLOUDWATCH_NAMESPACE", "CloudLLMRouter")
