import sys
import os

# Add project root to Python path
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import json

from google import genai
from app.core.config import settings


client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)


def generate_queries_batch():

    prompt = """
    You are a data generator for an AI router project.

    Generate 500 diverse user queries across these categories:

    1. Simple (score 1-3):
       Factual, "what is", "who is", weather, greetings.

    2. Medium (score 4-7):
       Summarization, reasoning, basic coding.

    3. Complex (score 8-10):
       Multi-step coding, advanced math, architecture design.

    Output ONLY valid JSON in this format:

    [
        {
            "query": "...",
            "complexity_score": 8
        }
    ]
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    raw = response.text.strip()

    # Remove Markdown code fences if Gemini adds them
    if raw.startswith("```json"):
        raw = raw[7:]

    if raw.endswith("```"):
        raw = raw[:-3]

    raw = raw.strip()

    data = json.loads(raw)

    # Create directory
    os.makedirs("data/processed", exist_ok=True)

    # Save dataset
    with open(
        "data/processed/complexity_dataset.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(data, f, indent=2)

    print(f"Generated {len(data)} queries with scores")

    print("Dataset saved to:")
    print("data/processed/complexity_dataset.json")


if __name__ == "__main__":
    generate_queries_batch()