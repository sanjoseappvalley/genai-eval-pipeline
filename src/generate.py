from dotenv import load_dotenv
import asyncio
import json
import os
import time
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()  # Load environment variables from .env file

# Initialize the official Google GenAI client (reads GEMINI_API_KEY from .env)
client = genai.Client()
# Free tier limit for gemini-3.5-flash-lite is 15 RPM (1 request per 4 seconds)
SEMAPHORE = asyncio.Semaphore(2)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=15, max=35),
    reraise=True, # <-- Exposes the real ClientError instead of RetryError, which is more useful for debugging
)
async def call_gemini(prompt_text: str) -> str:
    """
    Calls the Gemini API with the provided prompt text and returns the generated response.
    Retries up to 3 times with exponential backoff in case of failures.

    Uses the native async client (.aio) for better performance and concurrency.
    """
    response = await client.aio.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt_text,
    )
    return response.text if response.text else ""

async def process_item(item: dict, output_file: str):
    """
    Processes a single item by calling the Gemini API and writing the result to the output file.
    """
    prompt_text = item.get("prompt", "")
    if not prompt_text:
        print(f"Skipping item with missing prompt: {item}")
        return

    async with SEMAPHORE:
        start_time = time.perf_counter()
        try:
            output_text = await call_gemini(prompt_text)
            status = "success" if output_text else "empty_response"
        except Exception as e:
            output_text = str(e)
            status = "failed"
        
        latency = round(time.perf_counter() - start_time, 2)

        record = {
            "id": item["id"],
            "category": item.get("category", "general"),
            "prompt": prompt_text,
            "output": output_text,
            "status": status,
            "latency": latency,
        }

        # Append incrementally so pregress is saved on failure
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"Processed ID {item['id']} [{status}] in {latency}s")

        # Pace requests to stay safely under 15 RPM (~8.5s per worker * 2 workers = ~14 RPM)
        await asyncio.sleep(8.5)

async def main():
    os.makedirs("data", exist_ok=True)
    input_file = "data/prompts.jsonl"
    output_file = "data/outputs.jsonl"

    # Load any rows that ALREADY succeeded so we only re-run failed ones!
    succeeded_records = {}
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record.get("status") == "success":
                    succeeded_records[record["id"]] = record

    # Rewrite outputs.jsonl keeping only previously succeeded rows
    with open(output_file, "w", encoding="utf-8") as f:
        for record in succeeded_records.values():
            f.write(json.dumps(record) + "\n")

    with open(input_file, "r", encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f]

    remaining_prompts = [p for p in prompts if p["id"] not in succeeded_records]
    print(f"Already succeeded: {len(succeeded_records)} | Remaining to process: {len(remaining_prompts)}")

    tasks = [process_item(item, output_file) for item in remaining_prompts]
    await asyncio.gather(*tasks)

if __name__ == "__main__":
    asyncio.run(main())