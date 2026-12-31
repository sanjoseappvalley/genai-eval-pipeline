# GenAI Evaluation & Regression Pipeline (`genai-eval-pipeline`)

An end-to-end automated evaluation pipeline for Generative AI models featuring asynchronous batch inference, deterministic **LLM-as-a-Judge** scoring via structured Pydantic schemas, statistical human-alignment validation (**Cohen's Kappa** & **Bootstrap Confidence Intervals**), embedding-based failure clustering, and **Apache Airflow** orchestration.

---

## Architecture & Pipeline Flow

```text
data/prompts.jsonl (50 prompts: general + text/OCR rendering)
        │
        ▼
[1. src/generate.py] ──► Async inference (asyncio + Semaphore), exponential backoff retries, incremental JSONL checkpointing (gemini-3.5-flash-lite)
        │
        ▼
[2. src/evaluate.py] ──► LLM-as-a-Judge with Chain-of-Thought reasoning & strict Pydantic JSON schema (gemini-3.8-flash, temp=0.0)
        │
        ▼
[3. src/analyze.py]  ──► Quadratic Cohen's Kappa vs. human labels, 95% Bootstrap CIs, & K-Means failure clustering (gemini-embedding-2)
        │
        ▼
[4. dags/eval_dag.py] ─► Scheduled @daily Airflow DAG for continuous model regression testing
```

---

## Key Evaluation Results & Insights

### 1. Overall Model Performance (`gemini-3.5-flash-lite`, n=25 evaluated samples)

| Evaluation Dimension | Mean Score (1–5) | 95% Bootstrap Confidence Interval |
| :--- | :---: | :---: |
| **Prompt Adherence** | **3.48 / 5.00** | `[3.04, 4.00]` |
| **OCR / Text Accuracy** | **3.16 / 5.00** | `[2.64, 3.80]` |

### 2. Inter-Rater Agreement (Human vs. LLM Judge, n=18)
* **Prompt Adherence Quadratic κ:** `0.078`
* **OCR / Text Accuracy Quadratic κ:** `0.000`
* **Key Takeaway on Rubric & Dataset Design:** The low inter-rater agreement exposed a critical benchmark design flaw: multi-line block ASCII-art prompts introduce extreme visual ambiguity for human annotators compared to strict character-level LLM grading. In a production setting, this finding motivates separating **visual/ASCII layout tasks** from **deterministic text-rendering/OCR tasks** (e.g., exact JSON formatting, character-constrained strings, or vision-model OCR on rendered images) to achieve high inter-rater reliability (κ > 0.75).

### 3. Failure Mode Clustering (`gemini-embedding-2` + K-Means, n=15 failures ≤ 3/5)
* **Cluster 1 (1 item — `Spelling/Typo Error`):** Long multi-word celebratory banners (`"HAPPY BIRTHDAY"`) where horizontal character width caused letter truncation.
* **Cluster 2 (9 items — `Missing Required Text`, `Incomplete Text Rendering`, `Garbled ASCII Output`):** Complex multi-word block-letter signage (`"WELCOME HOME"`, `"MAIN STREET"`, `"DOWNTOWN"`) where the lightweight candidate model lost spatial alignment across rows.
* **Cluster 3 (5 items — `Spelling/Typo Error`):** High-contrast alphanumeric and short-phrase signs (`"OPEN 24/7"`, `"SALE TODAY"`, `"NO PARKING"`) suffering from character substitution in stylized fonts.

---

## Project Structure

```text
genai-eval-pipeline/
├── dags/
│   └── eval_dag.py            # Apache Airflow @daily regression DAG
├── data/
│   ├── prompts.jsonl          # Input evaluation dataset
│   ├── outputs.jsonl          # Checkpointed model responses & latency logs
│   ├── judge_scores.jsonl     # Structured LLM-as-a-Judge scores & reasoning
│   ├── human_labels.jsonl     # Manual human baseline ratings
│   └── eval_report.json       # Automated statistical & clustering summary
├── src/
│   ├── generate.py            # Step 1: Async batch inference with rate-limit pacing
│   ├── evaluate.py            # Step 2: Pydantic-enforced LLM-as-a-Judge
│   └── analyze.py             # Step 3: Cohen's Kappa, Bootstrap CIs, K-Means embeddings
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

1. **Create a virtual environment & install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Set your Gemini API key:**
   ```bash
   echo 'GEMINI_API_KEY="your_api_key_here"' > .env
   ```

3. **Run the pipeline stages:**
   ```bash
   python src/generate.py   # Async batch generation with auto-resume checkpointing
   python src/evaluate.py   # Structured LLM-as-a-Judge scoring
   python src/analyze.py    # Statistical validation & embedding failure clustering
   ```
