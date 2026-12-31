import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pydantic import ValidationError

from src.evaluate import JudgeEvaluation, evaluate_item
from src.analyze import compute_ci

# 1. Test Pydantic Schema Enforcement (Test Oracle Contract)
def test_judge_evaluation_schema_valid():
    valid = JudgeEvaluation(
        reasoning="Text rendered accurately with no typos.",
        prompt_adherence_score=5,
        ocr_text_accuracy_score=5,
        failure_category="None",
    )
    assert valid.prompt_adherence_score == 5
    assert valid.failure_category == "None"


def test_judge_evaluation_schema_rejects_out_of_bounds():
    with pytest.raises(ValidationError):
        JudgeEvaluation(
            reasoning="Invalid score test",
            prompt_adherence_score=6, # Must be 1-5
            ocr_text_accuracy_score=0, # Must be 1-5
            failure_category="Out of Bounds",
        )


# 2. Test Async Evaluation & JSONL checkpointing with Mocked Gemini API
@pytest.mark.asyncio
async def test_evaluate_item_writes_valid_jsonl(tmp_path):
    output_file = tmp_path / "judge_scores.jsonl"
    sample_record = {
        "id": 99,
        "category": "ocr_text",
        "prompt": "Render 'OPEN 24/7'",
        "output": "OPEN 24/7",
        "status": "success",
        "latency_sec": 0.45,
    }

    mock_eval = JudgeEvaluation(
        reasoning="Exact match.",
        prompt_adherence_score=5,
        ocr_text_accuracy_score=5,
        failure_category="None",
    )

    with patch("src.evaluate.judge_single_output", new=AsyncMock(return_value=mock_eval)), \
         patch("asyncio.sleep", new=AsyncMock()):
        await evaluate_item(sample_record, str(output_file))

    lines = output_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["id"] == 99
    assert saved["prompt_adherence_score"] == 5
    assert saved["ocr_text_accuracy_score"] == 5


@pytest.mark.asyncio
async def test_evaluate_item_handles_failed_generation(tmp_path):
    output_file = tmp_path / "judge_scores.jsonl"
    failed_record = {
        "id": 100,
        "prompt": "Render 'CLOSED'",
        "output": "429 RESOURCE_EXHAUSTED",
        "status": "failed",
    }

    with patch("asyncio.sleep", new=AsyncMock()):
        await evaluate_item(failed_record, str(output_file))

    saved = json.loads(output_file.read_text(encoding="utf-8").strip())
    assert saved["prompt_adherence_score"] == 1
    assert saved["failure_category"] == "API Generation Failure"


# 3. Test Statistical Confidence Interval Calculation
def test_compute_bootstrap_ci():
    scores = [5, 5, 4, 5, 4, 5, 5, 4]
    mean_val, ci_low, ci_high = compute_ci(scores)
    assert 4.0 <= ci_low <= mean_val <= ci_high <= 5.0


# 4. Test Golden Dataset Schema Integrity
def test_prompts_dataset_schema():
    with open("data/prompts.jsonl", "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    assert len(rows) > 0, "prompts.jsonl must not be empty"
    for row in rows:
        assert "id" in row and isinstance(row["id"], int)
        assert "prompt" in row and isinstance(row["prompt"], str) and len(row["prompt"]) > 0