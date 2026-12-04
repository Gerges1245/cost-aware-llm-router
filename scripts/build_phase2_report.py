"""Populate CS489_Phase2_Report_Template.docx into CS489_Phase2_Report_Draft.docx."""

from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

PROJECT_ROOT = Path(r"E:\gerges\fourth year\cloud\project")
TEMPLATE_PATH = PROJECT_ROOT / "CS489_Phase2_Report_Template.docx"
OUTPUT_PATH = PROJECT_ROOT / "CS489_Phase2_Report_Final.docx"
PLOTS_DIR = PROJECT_ROOT / "cloud-llm-router" / "artifacts" / "plots"


def set_para_text(para, text: str):
    """Replace paragraph text while preserving the first run's font/style if present."""
    if para.runs:
        first_run = para.runs[0]
        first_run.text = text
        first_run.font.italic = False
        # Clear blue guidance color if it was set
        if first_run.font.color and first_run.font.color.rgb:
            first_run.font.color.rgb = None
        for r in para.runs[1:]:
            r.text = ""
    else:
        para.text = text


def set_cell_text(cell, text: str):
    """Replace cell text cleanly."""
    if cell.paragraphs:
        set_para_text(cell.paragraphs[0], text)
        for p in cell.paragraphs[1:]:
            set_para_text(p, "")
    else:
        cell.text = text


def main():
    doc = Document(TEMPLATE_PATH)

    # --- Paragraphs ---
    replacements = {
        1: "Cost-Aware Query Routing Across Large Language Models for Cloud Inference Services",
        3: "",  # Remove blue guidance notice
        5: (
            "Abstract—Routing every user prompt to the largest Large Language Model (LLM) incurs high inference cost "
            "even when smaller, cheaper models can answer accurately. This work presents a cloud-deployed Cost-Aware "
            "Query Router built on Amazon Web Services (AWS) using Amazon S3 for dataset and artifact storage, "
            "Amazon EC2 for model training, evaluation, and FastAPI inference serving, and Amazon CloudWatch for "
            "operational telemetry. Using the RouterBench (0-shot) benchmark (36,481 unique prompts across 86 tasks and "
            "11 candidate LLMs), we compare Always-Large (GPT-4), Uniform-Random, and constant-cost Zero-Router "
            "baselines against a proposed lightweight Multi-Layer Perceptron (Proposed-MLP) router that predicts "
            "query-specific model quality and cost from all-MiniLM-L6-v2 embeddings. On the held-out test set "
            "(5,473 prompts) executed on AWS EC2 (t3.medium), Proposed-MLP achieves 76.71% accuracy—within 0.62 "
            "percentage points of Always-Large (77.33%)—while reducing average inference cost from $3.2442 to "
            "$1.2343 per 1,000 queries (61.96% cost savings) with 59.57 ms offline latency (20–22 ms in live API)."
        ),
        6: "Index Terms—AWS, cloud computing, cost-aware routing, inference optimization, large language models.",
        8: (
            "Large Language Model (LLM) inference services face a fundamental cost-quality trade-off: frontier models "
            "such as GPT-4 deliver strong accuracy across complex reasoning tasks but are orders of magnitude more "
            "expensive than compact models such as Mixtral-8x7B, Yi-34B, or Claude Instant. In production cloud "
            "deployments, sending every incoming query to the largest available model wastes substantial compute "
            "budget on routine prompts. Deploying a query router on the cloud is essential because it centralizes "
            "model selection behind a scalable REST API, stores versioned datasets and trained router artifacts in "
            "durable object storage, and monitors real-time routing latency. Building on our Phase 1 literature "
            "review, Phase 2 delivers a complete working prototype and experimental evaluation on AWS."
        ),
        10: "A working cloud-based prototype of the Cost-Aware LLM Query Router (FastAPI + Docker) deployed on Amazon EC2.",
        11: "A preprocessed, leak-free RouterBench (0-shot) dataset stored and accessed via Amazon S3.",
        12: "Baselines (Always-Large, Uniform-Random, Zero-Router) and a proposed query-specific quality-and-cost MLP router compared experimentally.",
        13: "Preliminary results on AWS EC2 showing 61.96% inference cost savings at 76.71% accuracy (vs. 77.33% for GPT-4) with 20–22 ms live API routing latency.",
        14: (
            "The remainder of this report is organized as follows: Section II reviews related work, Section III "
            "describes the dataset and preprocessing, Section IV details the AWS cloud architecture, Section V "
            "presents the methodology, Section VI outlines the experimental setup, Section VII discusses results, "
            "Section VIII notes limitations and future work, and Section IX concludes the report."
        ),
        16: (
            "Hu et al. [1] introduced RouterBench, a standardized benchmark of over 405,000 LLM inference records "
            "and a cost-quality evaluation framework using Average Improvement in Quality (AIQ), showing that simple "
            "KNN/MLP predictive routers achieve inconsistent gains over a query-independent Zero Router and omit "
            "live routing latency evaluation. Shirkavand et al. [2] proposed Cost-Aware Contrastive Routing (CSCR), "
            "aligning query embeddings with model fingerprints, though requiring offline profiling. Pulishetty et al. "
            "[3] used cross-attention between query and model representations to jointly predict quality and cost, "
            "limited to static model pools. Zhang et al. [4] extended routing to multi-turn agent trajectories "
            "(MTRouter), introducing trajectory-collection overhead beyond single-turn inference. Somerstep et al. [5] "
            "proposed CARROT, a rate-optimal plug-in router predicting both quality and cost per query. Addressing "
            "the gap identified in Phase 1, our system implements query-specific quality and cost prediction using "
            "a lightweight encoder, enforces strict prompt-level splitting, and measures end-to-end routing latency "
            "in a live AWS service."
        ),
        19: (
            "We use the RouterBench 0-shot dataset [1], [6], downloaded from Hugging Face "
            "(withmartian/routerbench, 99.57 MB). Each record contains a unique sample_id, prompt text, evaluation "
            "task name (eval_name across 86 benchmarks including HellaSwag, GSM8K, MMLU, ARC-Challenge, and "
            "WinoGrande), and ground-truth accuracy scores (0.0 to 1.0) plus USD inference costs (|total_cost) for "
            "11 candidate LLMs: GPT-4-1106-preview, Claude-v1, Claude-v2, Claude-Instant-v1, GPT-3.5-turbo-1106, "
            "Yi-34B-Chat, Mixtral-8x7B-Chat, Llama-2-70B-Chat, CodeLlama-34B-Instruct, WizardLM-13B-V1.2, and "
            "Mistral-7B-Chat. Table I summarizes the dataset."
        ),
        24: (
            "Preprocessing is executed by src/prepare_data.py: (1) raw model response text columns (|model_response) "
            "are dropped to reduce memory footprint; (2) prompt strings are trimmed and empty prompts removed; "
            "(3) duplicate prompts are removed (36,497 -> 36,481 unique prompts) so identical queries never appear "
            "across splits; (4) quality scores and costs are cast to float32 and float64 with zero missing values; "
            "and (5) prompts are split 70% train (25,536), 15% validation (5,472), and 15% test (5,473) with "
            "task-level stratification (eval_name) using random seed 42."
        ),
        26: (
            "Both raw and preprocessed datasets are stored in Amazon S3 under a structured prefix hierarchy: "
            "data/raw/routerbench_0shot.pkl for the original dataset, data/processed/{train,val,test}.parquet and "
            "dataset_summary.json for the clean splits, and artifacts/ for trained router bundles and evaluation "
            "plots. Scripts read from and write to S3 via boto3 using EC2 instance-profile credentials."
        ),
        29: (
            "Fig. 1 illustrates the end-to-end AWS architecture. A client sends an HTTP POST /route request to the "
            "FastAPI router service hosted on Amazon EC2. The EC2 instance loads the trained router bundle and "
            "preprocessed splits from Amazon S3, encodes the incoming prompt using all-MiniLM-L6-v2, predicts "
            "expected quality and cost across all 11 candidate LLMs, and returns the optimal model alongside "
            "estimated cost savings and routing latency. Operational metrics (RoutingLatency and "
            "EstimatedCostSavingsPct) are published to Amazon CloudWatch."
        ),
        31: "Fig. 1. AWS cloud architecture of the proposed Cost-Aware LLM Query Router showing S3, EC2, IAM LabRole, and CloudWatch data flow.",
        37: (
            "Access between Amazon EC2, Amazon S3, and Amazon CloudWatch is governed by the AWS Academy IAM "
            "instance profile (LabRole), eliminating hardcoded AWS access keys on the server. The EC2 instance runs "
            "inside the default VPC with a Security Group permitting inbound TCP port 22 (SSH) and TCP port 8000 "
            "(FastAPI service). S3 buckets use default server-side encryption (SSE-S3) with public access blocked."
        ),
        39: (
            "All experiments and serving run within the AWS Academy Sandbox budget ($50–$100 student credits) in "
            "us-east-1. Using pre-computed RouterBench model responses avoids live GPT-4/Claude API billing during "
            "training and evaluation. Running a single t3.medium EC2 instance ($0.0416/hour on-demand) and ~150 MB "
            "of Amazon S3 Standard storage ($0.023/GB-month) keeps total Phase 2 cloud cost under $0.25."
        ),
        42: (
            "We evaluate three baselines on the held-out test set: (1) Always-Large, which routes every prompt to "
            "gpt-4-1106-preview (highest benchmark accuracy at 77.33% and highest cost at $3.2442/1K queries); "
            "(2) Uniform-Random, which selects a candidate model uniformly at random (averaged over 50 random seeds); "
            "and (3) Zero-Router, a query-independent baseline that selects the single best fixed model on the "
            "validation set for each cost-sensitivity parameter lambda."
        ),
        44: (
            "Our proposed router (Proposed-MLP) embeds each prompt x into a 384-dimensional L2-normalized vector e(x) "
            "using sentence-transformers/all-MiniLM-L6-v2 (max_seq_length=256). Two lightweight Multi-Layer "
            "Perceptrons—a quality predictor (128, 64 hidden units) and a cost predictor (64, 32 hidden units)—"
            "estimate per-model accuracy q_hat_m(x) and cost c_hat_m(x) simultaneously. At inference time, the "
            "router selects the model maximizing cost-adjusted utility as in (1), where lambda >= 0 controls the "
            "cost-accuracy trade-off. We also evaluate Proposed-KNN (cosine similarity, k=40) and Proposed-Ridge."
        ),
        45: "m*(x) = argmax_m [ q_hat_m(x) - lambda * c_hat_m(x) ]        (1)",
        47: (
            "The prototype is implemented in Python 3.11 using pandas 3.1, scikit-learn 1.9, sentence-transformers "
            "6.3, PyTorch 2.15, FastAPI 0.165, Uvicorn 0.55, and boto3 1.44, packaged with a Dockerfile for "
            "reproducible deployment. Modules include src/prepare_data.py, src/train_and_eval.py, src/s3_utils.py, "
            "and src/api.py. Source code and reproduction instructions are hosted on GitHub: "
            "https://github.com/Gerges1245/cost-aware-llm-router"
        ),
        49: (
            "Experiments were executed on AWS EC2 (t3.medium, 2 vCPU, 4 GB RAM, Ubuntu 22.04 LTS, us-east-1, "
            "Instance ID i-020588905bb2e8596) using a strict prompt-level 70/15/15 split with random seed 42, "
            "sweeping lambda across 15 values from 0 to 2000 to trace the Pareto frontier. Evaluation metrics "
            "include Test Accuracy (%), Average Cost ($ per 1,000 queries), Total Test Cost ($), Cost Savings (%) "
            "relative to Always-Large, Normalized Area under the Cost-Accuracy hull (AIQ), and single-query "
            "Routing Latency (ms)."
        ),
        52: (
            "Table III compares Always-Large against Proposed-MLP at the validation-selected operating point on EC2 "
            "(lambda = 5.0). Proposed-MLP retains 76.71% accuracy—within 0.62 percentage points of Always-Large "
            "(77.33%)—while cutting total test-set cost from $17.7557 to $6.7551 (61.96% savings), outperforming "
            "Proposed-KNN (76.86% accuracy, 34.62% savings) and Uniform-Random (51.60% accuracy). Across the full "
            "lambda sweep, Proposed-MLP achieves an AIQ of 0.7435, outperforming Zero-Router (0.6924), Proposed-KNN "
            "(0.7365), and Proposed-Ridge (0.7401), compared to the theoretical Oracle upper bound of 0.8940."
        ),
        57: "Fig. 2. Cost-Accuracy Pareto trade-off curve (top) and accuracy vs. cost-savings comparison (bottom) on the RouterBench 0-shot test set.",
        59: (
            "On AWS EC2 (t3.medium), offline test-set routing latency averaged 59.57 ms per query. Live FastAPI "
            "inference at http://3.83.146.19:8000/route achieved 20.25–22.39 ms routing latency per query while "
            "publishing RoutingLatency and EstimatedCostSavingsPct telemetry to Amazon CloudWatch (Namespace: "
            "CloudLLMRouter), which is negligible compared to typical LLM generation latencies (500–3,000 ms)."
        ),
        61: (
            "Unlike Uniform-Random (which saves 74.74% cost but drops accuracy to 51.60%) and Zero-Router (which "
            "defaults to GPT-4 at lambda=10 for 0% savings), Proposed-MLP routes 59.9% of hard queries to GPT-4 "
            "while offloading 40.1% of queries to cheaper models such as Claude-Instant-v1 (20.8%), Yi-34B-Chat "
            "(12.1%), GPT-3.5-turbo-1106 (3.2%), and Mixtral-8x7B-Chat (1.9%). Predicting both query-specific "
            "quality and cost enables avoiding GPT-4 on long, expensive prompts where mid-tier models suffice."
        ),
        63: (
            "Current limitations include: (1) reliance on offline pre-computed responses from RouterBench 0-shot "
            "rather than live multi-provider LLM API calls; (2) evaluation on a single benchmark (RouterBench); and "
            "(3) routing based solely on prompt embeddings without cascading fallback. In the final phase, we plan "
            "to evaluate generalization on a second benchmark (e.g., SPROUT or LMSYS-Chat-1M) and add optional "
            "confidence-based cascading."
        ),
        65: (
            "We designed and implemented a Cost-Aware LLM Query Router on AWS using Amazon S3 (s3://cs489-llm-router), "
            "Amazon EC2 (t3.medium), and Amazon CloudWatch. On the RouterBench 0-shot test set (5,473 prompts), "
            "Proposed-MLP achieved 76.71% accuracy (nearly matching GPT-4's 77.33%) while reducing inference cost "
            "by 61.96% ($3.2442 to $1.2343 per 1,000 queries) with 20–22 ms live API routing overhead."
        ),
        71: '[1] Q. J. Hu et al., "ROUTERBENCH: A Benchmark for Multi-LLM Routing System," arXiv:2403.12031v2, Mar. 2024.',
        72: '[2] R. Shirkavand et al., "Cost-Aware Contrastive Routing for LLMs," in Proc. NeurIPS, 2025, arXiv:2508.12491v3.',
        73: '[3] R. Pulishetty et al., "One Head, Many Models: Cross-Attention Routing for Cost-Aware LLM Selection," arXiv:2509.09782v1, Sep. 2025.',
        74: '[4] Y. Zhang et al., "MTRouter: Cost-Aware Multi-Turn LLM Routing with History-Model Joint Embeddings," in Proc. ACL, Jul. 2026, pp. 44206–44226.',
    }

    for idx, text in replacements.items():
        set_para_text(doc.paragraphs[idx], text)

    # Add extra references [5] and [6] cleanly after P074
    p74 = doc.paragraphs[74]
    p74.insert_paragraph_before(
        '[5] S. Somerstep et al., "CARROT: A Cost Aware Rate Optimal Router," arXiv:2502.03261v2, May 2025.'
    ) if False else None
    # Append [5] and [6] inside P074 separated by newline so paragraph indices stay intact
    set_para_text(
        p74,
        '[4] Y. Zhang et al., "MTRouter: Cost-Aware Multi-Turn LLM Routing with History-Model Joint Embeddings," in Proc. ACL, Jul. 2026, pp. 44206–44226.\n'
        '[5] S. Somerstep et al., "CARROT: A Cost Aware Rate Optimal Router," arXiv:2502.03261v2, May 2025.\n'
        '[6] Martian, "RouterBench Dataset (0-shot)," Hugging Face, 2024. [Online]. Available: https://huggingface.co/datasets/withmartian/routerbench'
    )

    # --- Tables ---
    # Table 0: Authors
    authors = [
        "Mohamed Bahaa\nFaculty of Computer Science\nMSA University\nGiza, Egypt\nID: 247319\nmohamed.bahaa5@msa.edu.eg",
        "Gerges William\nFaculty of Computer Science\nMSA University\nGiza, Egypt\nID: 248271\ngerges.william@msa.edu.eg",
        "Nourhan Diaa\nFaculty of Computer Science\nMSA University\nGiza, Egypt\nID: 243667\nnourhan.diaa@msa.edu.eg",
        "Mariam Hassan\nFaculty of Computer Science\nMSA University\nGiza, Egypt\nID: 246557\nMariam.hassan5@msa.edu.eg",
    ]
    for ci, txt in enumerate(authors):
        set_cell_text(doc.tables[0].rows[0].cells[ci], txt)

    # Table 1: Dataset Summary
    t1_data = [
        ("Name and source", "RouterBench (0-shot), Hugging Face (withmartian/routerbench)"),
        ("Size", "36,497 raw rows (36,481 unique prompts), 99.57 MB"),
        ("Features / attributes", "Prompt text, eval_name (86 tasks), 11 model scores & costs"),
        ("Classes / labels", "11 candidate LLMs (GPT-4, Claude-v1/v2/Instant, GPT-3.5, Yi-34B, Mixtral-8x7B, etc.)"),
        ("Train / validation / test split", "70% / 15% / 15% (25,536 / 5,472 / 5,473 unique prompts)"),
        ("Cloud storage location", "s3://cs489-llm-router/data/ (raw & processed)"),
    ]
    for ri, (k, v) in enumerate(t1_data, start=1):
        set_cell_text(doc.tables[1].rows[ri].cells[0], k)
        set_cell_text(doc.tables[1].rows[ri].cells[1], v)

    # Table 2: Fig 1 Architecture Diagram (fits 1 IEEE column)
    c2 = doc.tables[2].rows[0].cells[0]
    set_cell_text(c2, "")
    c2.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c2.paragraphs[0].add_run().add_picture(str(PLOTS_DIR / "cloud_architecture.png"), width=Inches(3.15))

    # Table 3: Cloud Services Used
    t3_data = [
        ("Amazon S3", "Store raw RouterBench, processed splits, trained models & plots", "us-east-1, Standard class, SSE-S3"),
        ("Amazon EC2", "Preprocess data, train/eval routers & host FastAPI inference API", "Ubuntu 22.04, t3.medium (2 vCPU, 4 GB RAM), us-east-1"),
        ("Amazon CloudWatch", "Collect RoutingLatency, EstimatedCostSavingsPct & API logs", "Namespace: CloudLLMRouter, us-east-1"),
        ("AWS IAM (LabRole)", "Grant EC2 secure access to S3 and CloudWatch without static keys", "AWS Academy Sandbox LabRole"),
    ]
    for ri, row_vals in enumerate(t3_data, start=1):
        for ci, val in enumerate(row_vals):
            set_cell_text(doc.tables[3].rows[ri].cells[ci], val)

    # Table 4: Comparison of Baseline and Proposed Approach
    t4_headers = ["Approach", "Accuracy (%)", "Avg Cost ($/1K)", "Latency (ms)", "Savings (%)"]
    for ci, h in enumerate(t4_headers):
        set_cell_text(doc.tables[4].rows[0].cells[ci], h)
    t4_rows = [
        ("Always-Large (GPT-4)", "77.33%", "$3.2442", "0.00", "0.00%"),
        ("Proposed-MLP (lam=5)", "76.71%", "$1.2343", "59.57", "61.96%"),
        ("Delta vs. Baseline", "-0.62 pp", "-$2.0099", "+59.57 ms", "+61.96%"),
    ]
    for ri, rvals in enumerate(t4_rows, start=1):
        for ci, val in enumerate(rvals):
            set_cell_text(doc.tables[4].rows[ri].cells[ci], val)

    # Table 5: Fig 2 Results Graphs (fits 1 IEEE column)
    c5 = doc.tables[5].rows[0].cells[0]
    set_cell_text(c5, "")
    c5.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c5.paragraphs[0].add_run().add_picture(str(PLOTS_DIR / "cost_accuracy_curve.png"), width=Inches(3.15))
    p_bar = c5.add_paragraph()
    p_bar.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bar.add_run().add_picture(str(PLOTS_DIR / "baseline_comparison_bar.png"), width=Inches(3.15))

    # Table 6: Team Contributions
    t6_data = [
        ("Mohamed Bahaa", "247319", "Literature review, baseline implementation & evaluation"),
        ("Gerges William", "248271", "AWS cloud architecture, S3/EC2 deployment & FastAPI service"),
        ("Nourhan Diaa", "243667", "Dataset preprocessing, prompt-level splitting & CloudWatch metrics"),
        ("Mariam Hassan", "246557", "Proposed-MLP/KNN router experiments, plots & technical report"),
    ]
    for ri, rvals in enumerate(t6_data, start=1):
        for ci, val in enumerate(rvals):
            set_cell_text(doc.tables[6].rows[ri].cells[ci], val)

    # Appendix checkboxes & evidence screenshots
    set_para_text(doc.paragraphs[77], "☑\tLink to code repository with README: https://github.com/Gerges1245/cost-aware-llm-router")
    set_para_text(doc.paragraphs[78], "☑\tCloud storage path of the raw and preprocessed dataset: s3://cs489-llm-router/data/")
    set_para_text(doc.paragraphs[79], "☑\tScreenshots of the cloud console showing the services in Table II running (see Figs. A1–A4 below).")
    set_para_text(doc.paragraphs[80], "☑\tExecution logs and live FastAPI demo output showing cloud execution on EC2 (3.83.146.19:8000).")
    set_para_text(doc.paragraphs[81], "☑\tConfiguration details: Region us-east-1, EC2 t3.medium (i-020588905bb2e8596), seed=42, Python 3.10/3.11, scikit-learn, sentence-transformers, FastAPI 0.115.0.")

    # Switch to 1-column layout on a new page for Appendix screenshots
    new_sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sectPr = new_sec._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), "1")

    evidence = [
        ("Screenshot 2026-12-04 195258.png", "Fig. A1. Amazon S3 bucket (cs489-llm-router) storing raw/processed RouterBench data, code, and artifacts."),
        ("Screenshot 2026-12-04 195506.png", "Fig. A2. Amazon EC2 instance (CS489-LLM-Router-Server, t3.medium, i-020588905bb2e8596) running in us-east-1 with LabRole."),
        ("Screenshot 2026-12-04 195636.png", "Fig. A3. Live FastAPI Demo UI (http://3.83.146.19:8000) routing a query to mixtral-8x7b-chat with 93.5% savings and 16.79 ms latency."),
        ("Screenshot 2026-12-04 195936.png", "Fig. A4. Amazon CloudWatch custom namespace (CloudLLMRouter) recording EstimatedCostSavingsPct telemetry."),
    ]
    for fname, caption in evidence:
        img_path = PROJECT_ROOT / fname
        if img_path.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(str(img_path), width=Inches(6.2))
            p_cap = doc.add_paragraph(caption)
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.runs[0].font.size = doc.paragraphs[31].runs[0].font.size if doc.paragraphs[31].runs else None

    doc.save(OUTPUT_PATH)
    print(f"Saved Phase 2 Report Draft to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
