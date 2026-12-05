"""FastAPI Cloud Inference Routing Service & Live Demo UI."""

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.config import ARTIFACTS_DIR, S3_ARTIFACTS_PREFIX, S3_BUCKET
from src.s3_utils import download_file_from_s3, put_cloudwatch_metric

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STATE: dict = {}


def load_artifacts():
    """Load trained router bundle and SentenceTransformer encoder."""
    bundle_path = ARTIFACTS_DIR / "router_bundle.joblib"
    if not bundle_path.exists():
        if S3_BUCKET:
            logger.info("Downloading router_bundle.joblib from S3 bucket %s...", S3_BUCKET)
            download_file_from_s3(
                S3_BUCKET, f"{S3_ARTIFACTS_PREFIX}/router_bundle.joblib", bundle_path
            )
        else:
            raise FileNotFoundError(
                f"Router bundle not found at {bundle_path}. Run python -m src.train_and_eval first."
            )

    bundle = joblib.load(bundle_path)
    encoder = SentenceTransformer(bundle["embedding_model"])
    encoder.max_seq_length = 256
    STATE["bundle"] = bundle
    STATE["encoder"] = encoder
    STATE["requests_served"] = 0
    logger.info("Loaded router bundle (%d candidate models).", len(bundle["models"]))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield
    STATE.clear()


app = FastAPI(
    title="Cost-Aware LLM Query Router API",
    description="Routes incoming queries to the cheapest LLM likely to answer accurately.",
    version="1.0.0",
    lifespan=lifespan,
)


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User query to route.")
    cost_sensitivity: Optional[float] = Field(
        default=None, ge=0.0, le=5000.0, description="Trade-off lambda (higher = prefer cheaper models)."
    )


@app.get("/health")
def health():
    bundle = STATE.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Router not loaded")
    return {
        "status": "healthy",
        "models_count": len(bundle["models"]),
        "default_lambda": bundle["default_lambda"],
        "requests_served": STATE.get("requests_served", 0),
        "s3_bucket": S3_BUCKET or "local",
    }


@app.get("/models")
def list_models():
    bundle = STATE.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Router not loaded")
    return {"models": bundle["model_stats"]}


@app.get("/metrics")
def get_metrics():
    metrics_path = ARTIFACTS_DIR / "metrics_summary.json"
    if not metrics_path.exists() and S3_BUCKET:
        download_file_from_s3(S3_BUCKET, f"{S3_ARTIFACTS_PREFIX}/metrics_summary.json", metrics_path)
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics_summary.json not found")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/route")
def route_query(req: RouteRequest):
    bundle = STATE.get("bundle")
    encoder: SentenceTransformer = STATE.get("encoder")
    if not bundle or encoder is None:
        raise HTTPException(status_code=503, detail="Router not loaded")

    lam = bundle["default_lambda"] if req.cost_sensitivity is None else req.cost_sensitivity

    t0 = time.perf_counter()
    emb = encoder.encode([req.prompt], normalize_embeddings=True)
    pred_qual = np.clip(bundle["qual_model"].predict(emb)[0], 0.0, 1.0)
    pred_cost = np.clip(bundle["cost_model"].predict(emb)[0] / 1000.0, 0.0, None)
    utility = pred_qual - lam * pred_cost
    best_idx = int(np.argmax(utility))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    models = bundle["models"]
    selected_model = models[best_idx]
    est_cost = float(pred_cost[best_idx])
    ref_cost = float(bundle["always_large_avg_cost_usd"])
    savings_pct = max(0.0, (1.0 - est_cost / ref_cost) * 100.0) if ref_cost > 0 else 0.0

    order = np.argsort(utility)[::-1][:5]
    candidates = [
        {
            "model": models[i],
            "predicted_quality": round(float(pred_qual[i]), 4),
            "estimated_cost_usd": round(float(pred_cost[i]), 6),
            "utility": round(float(utility[i]), 4),
        }
        for i in order
    ]

    STATE["requests_served"] = STATE.get("requests_served", 0) + 1
    put_cloudwatch_metric("RoutingLatency", latency_ms, unit="Milliseconds", model_name=selected_model)
    put_cloudwatch_metric("EstimatedCostSavingsPct", savings_pct, unit="Percent")

    return {
        "selected_model": selected_model,
        "predicted_quality": round(float(pred_qual[best_idx]), 4),
        "estimated_cost_usd": round(est_cost, 6),
        "always_large_avg_cost_usd": round(ref_cost, 6),
        "estimated_savings_pct": round(savings_pct, 2),
        "cost_sensitivity_lambda": lam,
        "routing_latency_ms": round(latency_ms, 2),
        "candidates": candidates,
    }


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Cost-Aware LLM Query Router — Cloud Demo</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 18px; background: #f8fafc; color: #0f172a; }
    .card { background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); margin-bottom: 20px; }
    h1 { font-size: 1.45rem; margin-top: 0; }
    textarea { width: 100%; min-height: 95px; padding: 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 0.95rem; box-sizing: border-box; }
    .row { display: flex; align-items: center; gap: 14px; margin: 14px 0; flex-wrap: wrap; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 20px; border-radius: 8px; font-size: 0.95rem; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    .pill { display: inline-block; background: #e0f2fe; color: #0369a1; padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 0.9rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-top: 14px; }
    .stat { background: #f1f5f9; padding: 12px; border-radius: 8px; }
    .stat small { color: #475569; display: block; }
    .stat strong { font-size: 1.15rem; }
    table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 0.9rem; }
    th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e2e8f0; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Cost-Aware LLM Query Router (AWS Cloud Service)</h1>
    <p>Enter a prompt to route it to the cheapest LLM likely to answer accurately.</p>
    <textarea id="prompt" placeholder="e.g., What is the capital of Egypt?  OR  Solve the integral of x^2 * e^x dx step by step."></textarea>
    <div class="row">
      <label>Cost Sensitivity (&lambda;): <strong id="lamVal">50</strong></label>
      <input type="range" id="lam" min="0" max="1000" step="10" value="50" oninput="document.getElementById('lamVal').innerText=this.value" />
      <button onclick="routeQuery()">Route Query</button>
    </div>
  </div>
  <div class="card" id="result" style="display:none;">
    <div>Selected Model: <span class="pill" id="selModel"></span></div>
    <div class="grid">
      <div class="stat"><small>Predicted Quality</small><strong id="predQual"></strong></div>
      <div class="stat"><small>Estimated Cost</small><strong id="estCost"></strong></div>
      <div class="stat"><small>Savings vs GPT-4</small><strong id="savings"></strong></div>
      <div class="stat"><small>Routing Latency</small><strong id="latency"></strong></div>
    </div>
    <table>
      <thead><tr><th>Candidate Model</th><th>Pred. Quality</th><th>Est. Cost ($)</th><th>Utility</th></tr></thead>
      <tbody id="candBody"></tbody>
    </table>
  </div>
  <div class="card" id="evalCard">
    <h2 style="font-size:1.15rem;margin-top:0;">Evaluation Results (Train / Validation / Test &amp; Baselines)</h2>
    <p id="aiqText" style="color:#475569;font-size:0.9rem;margin:4px 0 10px;"></p>
    <h3 style="font-size:0.98rem;margin:12px 0 4px;">Train / Validation / Test Split Accuracy &amp; Cost</h3>
    <table>
      <thead><tr><th>Split</th><th>Queries</th><th>Always-Large Acc</th><th>Random Acc</th><th>Proposed-MLP Acc</th><th>Cost Savings</th></tr></thead>
      <tbody id="splitBody"></tbody>
    </table>
    <h3 style="font-size:0.98rem;margin:16px 0 4px;">Test Set Baseline Comparison</h3>
    <table>
      <thead><tr><th>Approach</th><th>Accuracy</th><th>Avg Cost ($/1K)</th><th>Cost Savings</th><th>Latency</th></tr></thead>
      <tbody id="compBody"></tbody>
    </table>
  </div>
  <script>
    async function loadMetrics() {
      try {
        const res = await fetch('/metrics');
        if (!res.ok) return;
        const m = await res.json();
        document.getElementById('aiqText').innerText =
          `Operating λ=${m.operating_lambda} | MLP Train Time=${m.mlp_train_time_sec}s | AIQ: Proposed-MLP=${m.aiq_scores['Proposed-MLP']} vs Zero-Router=${m.aiq_scores['Zero-Router']} (Oracle=${m.aiq_scores['Oracle']})`;
        if (m.split_comparison) {
          document.getElementById('splitBody').innerHTML = m.split_comparison.map(s =>
            `<tr><td>${s.Split}</td><td>${s.Queries}</td><td>${s['Always-Large Acc (%)']}%</td><td>${s['Random Acc (%)']}%</td><td><strong>${s['Proposed-MLP Acc (%)']}%</strong></td><td>${s['Cost Savings (%)']}%</td></tr>`
          ).join('');
        }
        if (m.comparison) {
          document.getElementById('compBody').innerHTML = m.comparison.map(c =>
            `<tr><td>${c.Approach}</td><td><strong>${c['Accuracy (%)']}%</strong></td><td>$${c['Avg Cost ($/1K)']}</td><td>${c['Cost Savings (%)']}%</td><td>${c['Routing Latency (ms)']} ms</td></tr>`
          ).join('');
        }
      } catch (e) {}
    }
    loadMetrics();
    async function routeQuery() {
      const prompt = document.getElementById('prompt').value.trim();
      if (!prompt) return;
      const lam = parseFloat(document.getElementById('lam').value);
      const res = await fetch('/route', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({prompt, cost_sensitivity: lam})
      });
      const data = await res.json();
      document.getElementById('result').style.display = 'block';
      document.getElementById('selModel').innerText = data.selected_model;
      document.getElementById('predQual').innerText = (data.predicted_quality * 100).toFixed(1) + '%';
      document.getElementById('estCost').innerText = '$' + data.estimated_cost_usd.toFixed(6);
      document.getElementById('savings').innerText = data.estimated_savings_pct.toFixed(1) + '%';
      document.getElementById('latency').innerText = data.routing_latency_ms.toFixed(2) + ' ms';
      const tbody = document.getElementById('candBody');
      tbody.innerHTML = data.candidates.map(c =>
        `<tr><td>${c.model}</td><td>${(c.predicted_quality*100).toFixed(1)}%</td><td>$${c.estimated_cost_usd.toFixed(6)}</td><td>${c.utility.toFixed(4)}</td></tr>`
      ).join('');
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def demo_ui():
    return DEMO_HTML
