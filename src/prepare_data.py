"""Preprocess RouterBench 0-shot dataset with leak-free prompt-level splitting."""

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_PKL_FILENAME,
    RAW_PKL_PATH,
    S3_BUCKET,
    S3_PROCESSED_PREFIX,
    S3_RAW_PREFIX,
)
from src.s3_utils import download_file_from_s3, upload_directory_to_s3, upload_file_to_s3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_raw_dataframe(raw_path: Path = RAW_PKL_PATH) -> pd.DataFrame:
    """Load routerbench_0shot.pkl, downloading from S3 if needed."""
    if not raw_path.exists():
        if S3_BUCKET:
            logger.info("Local raw file missing; downloading from S3 bucket %s...", S3_BUCKET)
            download_file_from_s3(S3_BUCKET, f"{S3_RAW_PREFIX}/{RAW_PKL_FILENAME}", raw_path)
        else:
            raise FileNotFoundError(f"Raw dataset not found at {raw_path} and S3_BUCKET is not set.")

    logger.info("Loading raw dataset from %s...", raw_path)
    with open(raw_path, "rb") as f:
        df = pickle.load(f)
    return df


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Clean columns, drop heavy response text, and deduplicate by prompt."""
    model_names = sorted([c for c in df.columns if f"{c}|total_cost" in df.columns])
    cost_cols = [f"{m}|total_cost" for m in model_names]
    keep_cols = ["sample_id", "prompt", "eval_name", "oracle_model_to_route_to"] + model_names + cost_cols

    clean_df = df[keep_cols].copy()
    clean_df["prompt"] = clean_df["prompt"].astype(str).str.strip()
    clean_df = clean_df[clean_df["prompt"].str.len() > 0]

    # Deduplicate by prompt so identical queries never leak across splits
    before = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["prompt"], keep="first").reset_index(drop=True)
    logger.info("Deduplicated prompts: %d -> %d rows", before, len(clean_df))

    for m in model_names:
        clean_df[m] = pd.to_numeric(clean_df[m], errors="coerce").fillna(0.0).astype(np.float32)
        clean_df[f"{m}|total_cost"] = (
            pd.to_numeric(clean_df[f"{m}|total_cost"], errors="coerce").fillna(0.0).astype(np.float64)
        )

    return clean_df, model_names


def split_dataset(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into 70% train, 15% validation, 15% test with stratification where possible."""
    eval_counts = df["eval_name"].value_counts()
    strat_col = df["eval_name"].where(df["eval_name"].map(eval_counts) >= 20, "__other__")

    train_df, temp_df, _, temp_strat = train_test_split(
        df, strat_col, test_size=0.30, random_state=seed, stratify=strat_col
    )
    strat_second = temp_strat if temp_strat.value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=strat_second
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def main():
    parser = argparse.ArgumentParser(description="Preprocess RouterBench 0-shot dataset.")
    parser.add_argument("--upload-s3", action="store_true", help="Upload raw & processed data to S3.")
    parser.add_argument("--bucket", default=S3_BUCKET, help="Target S3 bucket.")
    args = parser.parse_args()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataframe()
    clean_df, model_names = preprocess_dataframe(raw_df)
    train_df, val_df, test_df = split_dataset(clean_df)

    train_df.to_parquet(PROCESSED_DATA_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DATA_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DATA_DIR / "test.parquet", index=False)

    summary = {
        "raw_rows": int(len(raw_df)),
        "clean_unique_prompts": int(len(clean_df)),
        "num_eval_tasks": int(clean_df["eval_name"].nunique()),
        "num_models": len(model_names),
        "models": model_names,
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "random_seed": RANDOM_SEED,
    }
    with open(PROCESSED_DATA_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved splits to %s: %s", PROCESSED_DATA_DIR, summary["splits"])

    if args.upload_s3:
        bucket = args.bucket
        if not bucket:
            raise ValueError("--upload-s3 requires --bucket or S3_BUCKET env var.")
        upload_file_to_s3(RAW_PKL_PATH, bucket, f"{S3_RAW_PREFIX}/{RAW_PKL_FILENAME}")
        upload_directory_to_s3(PROCESSED_DATA_DIR, bucket, S3_PROCESSED_PREFIX)


if __name__ == "__main__":
    main()
