# Cost-Aware Query Routing Across Large Language Models for Cloud Inference Services

**CS489 — Cloud Computing Course Project (Project 3)**  
**Team Members (MSA University):**
- Mohamed Bahaa (ID: 247319)
- Gerges William (ID: 248271)
- Nourhan Diaa (ID: 243667)
- Mariam Hassan (ID: 246557)

---

## Overview
Sending every query to the largest LLM is expensive when a smaller, cheaper model often answers just as well. This project implements a **Cost-Aware Query Router** trained on **RouterBench (0-shot)** using lightweight query embeddings (`all-MiniLM-L12-v2`) to predict each candidate LLM's expected quality and cost, selecting the cheapest model likely to answer accurately.

The system is designed for **AWS** (`Amazon S3`, `Amazon EC2`, and `Amazon CloudWatch`), exposing a real-time **FastAPI** routing endpoint (`/route`) with an interactive demo UI and measuring actual cloud routing latency.

## Project Structure
```text
cloud-llm-router/
├── aws/
│   ├── deploy_ec2.sh          # EC2 bootstrap, training, and API launch script
│   └── upload_to_s3.py        # CLI to upload raw/processed data & artifacts to S3
├── src/
│   ├── config.py              # Paths, AWS/S3 settings, model & seed config
│   ├── s3_utils.py            # Boto3 S3 upload/download & CloudWatch metric helpers
│   ├── prepare_data.py        # Prompt-level 70/15/15 split & preprocessing
│   ├── train_and_eval.py      # Baselines, proposed routers, metrics & plots
│   └── api.py                 # FastAPI inference routing service + Demo UI
├── Dockerfile                 # Container image for cloud deployment
├── requirements.txt
└── README.md
```

## Quickstart (Local or EC2)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Preprocess dataset (prompt-level split, zero leakage):**
   ```bash
   python -m src.prepare_data
   ```
   *(Add `--upload-s3` when `S3_BUCKET` is set to upload raw and processed splits to Amazon S3.)*

3. **Train baselines & proposed routers, evaluate, and generate plots:**
   ```bash
   python -m src.train_and_eval
   ```
   *(Add `--upload-s3` to upload trained model artifacts, metrics, and plots to S3.)*

4. **Run the FastAPI Router Service:**
   ```bash
   uvicorn src.api:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` (or `http://<EC2-PUBLIC-IP>:8000`) for the interactive Live Demo UI, or `http://localhost:8000/docs` for Swagger API docs.

## AWS Cloud Deployment (AWS Academy Sandbox / EC2 + S3)
1. Create an S3 bucket (e.g., `cs489-llm-router-<your-id>`).
2. Upload `data/raw/routerbench_0shot.pkl` to `s3://<bucket>/data/raw/routerbench_0shot.pkl` (or run `python -m aws.upload_to_s3 --bucket <bucket> --raw`).
3. Launch an Ubuntu EC2 instance (`t3.medium` or `t3.large`) with IAM Instance Profile `LabRole` and Security Group allowing TCP `22` and `8000`.
4. SSH into EC2, clone/copy this repo, export `S3_BUCKET=<bucket>`, and run:
   ```bash
   bash aws/deploy_ec2.sh
   ```
