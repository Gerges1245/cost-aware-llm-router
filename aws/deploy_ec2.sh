#!/usr/bin/env bash
set -euo pipefail

# EC2 Bootstrap & Deployment Script for AWS Academy Learner Lab / Sandbox
# Prerequisites:
#   - Ubuntu 22.04 / 24.04 EC2 instance (t3.medium or t3.large recommended)
#   - IAM Instance Profile attached: LabRole (in AWS Academy) or S3+CloudWatch role
#   - Security Group allowing inbound TCP 22 (SSH) and TCP 8000 (FastAPI)

export S3_BUCKET="${S3_BUCKET:?Please export S3_BUCKET=<your-bucket-name>}"
export AWS_REGION="${AWS_REGION:-us-east-1}"

echo "=== 1. Updating system & installing Python/Docker ==="
sudo apt-get update -y
sudo apt-get install -y python3-pip python3-venv git curl

echo "=== 2. Setting up Python virtual environment ==="
python3 -m venv venv
source venv/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt

echo "=== 3. Downloading raw RouterBench data from S3 (if present) ==="
mkdir -p data/raw data/processed artifacts/plots
python -m src.s3_utils || true
python -c "
import os
from pathlib import Path
from src.config import RAW_PKL_PATH, S3_BUCKET, S3_RAW_PREFIX, RAW_PKL_FILENAME
from src.s3_utils import download_file_from_s3
if not RAW_PKL_PATH.exists():
    download_file_from_s3(S3_BUCKET, f'{S3_RAW_PREFIX}/{RAW_PKL_FILENAME}', RAW_PKL_PATH)
"

echo "=== 4. Running data preprocessing & uploading processed splits to S3 ==="
python -m src.prepare_data --upload-s3

echo "=== 5. Training & evaluating routers on EC2 + uploading artifacts to S3 ==="
python -m src.train_and_eval --upload-s3

echo "=== 6. Starting FastAPI Router Inference Service on port 8000 ==="
nohup uvicorn src.api:app --host 0.0.0.0 --port 8000 > router_api.log 2>&1 &
echo "Router API started! Access at http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4):8000"
