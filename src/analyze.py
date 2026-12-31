import json
import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from sklearn.metrics import cohen_kappa_score
from sklearn.cluster import KMeans
from scipy.stats import bootstrap

load_dotenv()
client = genai.Client()

def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def compute_ci(scores: list[int | float]) -> tuple[float, float, float]:
    """Compute the 95% confidence interval for a list of scores."""
    arr = np.array(scores, dtype=float)
    mean_val = float(np.mean(arr))
    res = bootstrap((arr,), np.mean, confidence_level=0.95, n_resamples=2000, random_state=42)
    return round(mean_val, 3), round(res.confidence_interval.low, 3), round(float(res.confidence_interval.high), 3)

def get_embeddings(texts: list[str]) -> np.ndarray:
    vectors = []
    for text in texts:
        response = client.models.embed_content(
            model="gemini-embedding-2",
            contents=text,
        )
        vectors.append(response.embeddings[0].values)
    return np.array(vectors, dtype=float)


def main():
    judge_records = load_jsonl("data/judge_scores.jsonl")
    human_records = load_jsonl("data/human_labels.jsonl")

    judge_by_id = {record["id"]: record for record in judge_records if record.get("prompt_adherence_score") is not None}

    # 1. Inter-Rater Agreement (Cohen's Kappa) on overlapping human-labeled IDs
    h_adh, j_adh, h_ocr, j_ocr = [], [], [], []
    for h in human_records:
        rec_id = h["id"]
        if rec_id in judge_by_id:
            j = judge_by_id[rec_id]
            h_adh.append(h["human_adherence_score"])
            j_adh.append(j["prompt_adherence_score"])
            h_ocr.append(h["human_ocr_score"])
            j_ocr.append(j["ocr_text_accuracy_score"])

    kappa_adh = cohen_kappa_score(h_adh, j_adh, weights="quadratic")
    kappa_ocr = cohen_kappa_score(h_ocr, j_ocr, weights="quadratic")

    print("=" * 60)
    print(f"INTER-RATER AGREEMENT (n={len(h_adh)} human vs. LLM Judge)")
    print("=" * 60)
    print(f"Prompt Adherence Quadratic Kappa : {kappa_adh:.3f}")
    print(f"OCR Text Accuracy Quadratic Kappa : {kappa_ocr:.3f}\n")

    # 2. Overall Performance & 95% Bootstrap Confidence Intervals (all 50 items)
    all_adh = [r["prompt_adherence_score"] for r in judge_by_id.values()]
    all_ocr = [r["ocr_text_accuracy_score"] for r in judge_by_id.values()]

    adh_mean, adh_lo, adh_hi = compute_ci(all_adh)
    ocr_mean, ocr_lo, ocr_hi = compute_ci(all_ocr)

    print("=" * 60)
    print(f"OVERALL BENCHMARK SCORES (n={len(all_adh)}, 95% Bootstrap CI)")
    print("=" * 60)
    print(f"Prompt Adherence : {adh_mean}/5 [95% CI: {adh_lo} - {adh_hi}]")
    print(f"OCR Text Accuracy : {ocr_mean}/5 [95% CI: {ocr_lo} - {ocr_hi}]\n")

    # 3. Failure Mode Clustering via gemini-embedding-2
    failures = [
        r for r in judge_by_id.values()
        if r["prompt_adherence_score"] <= 3 or r["ocr_text_accuracy_score"] <= 3
    ]

    print("=" * 60)
    print(f"FAILURE ANALYSIS & EMBEDDING CLUSTERS (n={len(failures)} low-scoring items)")
    print("=" * 60)

    if len(failures) < 3:
        print("Fewer than 3 failure cases found; skipping K-Means clustering.")
        return

    texts_to_embed = [
        f"Prompt: {r['prompt']} | Judge Reasoning: {r['judge_reasoning']}"
        for r in failures
    ]
    embeddings = get_embeddings(texts_to_embed)

    n_clusters = min(3, len(failures))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(embeddings)

    summary_clusters = {}
    for cluster_id in range(n_clusters):
        items = [failures[i] for i in range(len(failures)) if labels[i] == cluster_id]
        tags = list({it.get("failure_category", "Unknown") for it in items})
        print(f"\nCluster {cluster_id + 1} ({len(items)} items) | Judge Tags: {', '.join(tags)}")
        for sample in items[:3]:
            print(f"  - [ID {sample['id']}] {sample['prompt'][:85]}...")
        summary_clusters[f"cluster_{cluster_id + 1}"] = {
            "count": len(items),
            "tags": tags,
            "sample_ids": [it["id"] for it in items[:5]],
        }

    # Save structured summary report for README / Airflow artifacts
    report = {
        "sample_size_total": len(all_adh),
        "sample_size_human_eval": len(h_adh),
        "cohens_kappa_quadratic": {
            "prompt_adherence": round(float(kappa_adh), 3),
            "ocr_text_accuracy": round(float(kappa_ocr), 3),
        },
        "scores_95_ci": {
            "prompt_adherence": {"mean": adh_mean, "ci_low": adh_lo, "ci_high": adh_hi},
            "ocr_text_accuracy": {"mean": ocr_mean, "ci_low": ocr_lo, "ci_high": ocr_hi},
        },
        "failure_clusters": summary_clusters,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved full statistical report to data/eval_report.json")

if __name__ == "__main__":
    main()