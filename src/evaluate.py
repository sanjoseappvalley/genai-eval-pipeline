from dotenv import load_dotenv
import asyncio
import json
import os
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()  # Load environment variables from .env file

# Initialize client (reads GEMINI_API_KEY from environment)
client = genai.Client()

# Keep concurrency low (3) for gemini-2.5-pro free-tier rate limits
SEMAPHORE = asyncio.Semaphore(1)


# 1. Define the strict Pydantic schema for the Judge's output
class JudgeEvaluation(BaseModel):
    reasoning: str = Field(
        description="Step-by-step justification evaluating prompt adherence and exact text/OCR accuracy before assigning scores."
    )
    prompt_adherence_score: int = Field(
        ge=1,
        le=5,
        description="1 to 5 score for how well the output followed all formatting, tone, and content instructions.",
    )
    ocr_text_accuracy_score: int = Field(
        ge=1,
        le=5,
        description="1 to 5 score for exact spelling, casing, numbers, and character accuracy. Score 5 if no specific text/OCR constraints were requested and text is clean.",
    )
    failure_category: str = Field(
        description="If either score <= 3, provide a short 2-4 word failure tag (e.g., 'Spelling/Typo Error', 'Ignored Formatting Constraint', 'Hallucinated Text'). Otherwise 'None'."
    )


SYSTEM_RUBRIC = """
You are a strict, objective AI Evaluation Judge. Your job is to grade a candidate model's response against the user's original prompt.

SCORING RUBRIC (1 to 5):
Prompt Adherence:
- 5: Followed every explicit and implicit instruction completely.
- 4: Followed core instructions with minor stylistic/formatting deviations.
- 3: Partially followed instructions; missed at least one clear constraint.
- 2: Failed multiple constraints or misunderstood the core request.
- 1: Completely irrelevant, empty, or refused a safe prompt.

OCR / Exact Text Accuracy:
- 5: Every requested word, quote, number, casing, or ASCII/text layout is 100% character-accurate (or no strict text rendering was required).
- 4: Minor punctuation or capitalization slip, but words/numbers are intact.
- 3: One noticeable typo, missing word, or character error in required text.
- 2: Multiple spelling errors, garbled characters, or wrong numbers.
- 1: Failed to render the requested text altogether.

Always write your detailed reasoning FIRST before deciding on the numeric scores.
"""


@retry(
    stop=stop_after_attempt(4), 
    wait=wait_exponential(multiplier=2, min=15, max=35),
    reraise=True,  # Exposes the real ClientError instead of RetryError
)
async def judge_single_output(prompt_text: str, model_output: str) -> JudgeEvaluation:
    eval_prompt = f"""
    ORIGINAL PROMPT:
    {prompt_text}

    CANDIDATE MODEL OUTPUT:
    {model_output}
    """

    response = await client.aio.models.generate_content(
        model="gemini-3.8-flash",
        contents=eval_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_RUBRIC,
            response_mime_type="application/json",
            response_schema=JudgeEvaluation,
            temperature=0.0,  # Deterministic grading
        ),
    )

    # Parse validated JSON back into the Pydantic model
    return JudgeEvaluation.model_validate_json(response.text)


async def evaluate_item(record: dict, output_file: str):
    async with SEMAPHORE:
        # Skip grading if generation itself crashed
        if record.get("status") != "success":
            scored_record = {
                **record,
                "judge_reasoning": "Generation failed prior to evaluation.",
                "prompt_adherence_score": 1,
                "ocr_text_accuracy_score": 1,
                "failure_category": "API Generation Failure",
            }
        else:
            try:
                evaluation = await judge_single_output(record["prompt"], record["output"])
                scored_record = {
                    **record,
                    "judge_reasoning": evaluation.reasoning,
                    "prompt_adherence_score": evaluation.prompt_adherence_score,
                    "ocr_text_accuracy_score": evaluation.ocr_text_accuracy_score,
                    "failure_category": evaluation.failure_category,
                }
            except Exception as e:
                scored_record = {
                    **record,
                    "judge_reasoning": f"Judge error: {str(e)}",
                    "prompt_adherence_score": None,
                    "ocr_text_accuracy_score": None,
                    "failure_category": "Judge API Error",
                }

        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(scored_record) + "\n")

        print(
            f"Judged ID {record['id']} | Adherence: {scored_record['prompt_adherence_score']}/5 | "
            f"OCR: {scored_record['ocr_text_accuracy_score']}/5 | Tag: {scored_record['failure_category']}"
        )
        await asyncio.sleep(6.5)  # Pace requests to stay safely under 5 RPM for gemini-3.8-flash free tier


async def main():
    input_file = "data/outputs.jsonl"
    output_file = "data/judge_scores.jsonl"

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Missing {input_file}. Run src/generate.py first.")

    # 1. Load rows that ALREADY have a valid numeric score
    succeeded_records = {}
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if isinstance(rec.get("prompt_adherence_score"), int):
                        succeeded_records[rec["id"]] = rec

    # 2. Rewrite judge_scores.jsonl keeping only valid scored rows
    with open(output_file, "w", encoding="utf-8") as f:
        for rec in succeeded_records.values():
            f.write(json.dumps(rec) + "\n")

    # 3. Filter inputs to only run the remaining IDs
    with open(input_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    remaining_records = [r for r in records if r["id"] not in succeeded_records]
    print(f"Already judged: {len(succeeded_records)} | Remaining to judge: {len(remaining_records)}")

    tasks = [evaluate_item(rec, output_file) for rec in remaining_records]
    await asyncio.gather(*tasks)
    print(f"\nEvaluation complete! Total items in {output_file}: {len(records)}")



if __name__ == "__main__":
    asyncio.run(main())
