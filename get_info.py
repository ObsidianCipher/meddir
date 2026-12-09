import os

import dotenv
import requests
from google import genai
from google.genai import types

dotenv.load_dotenv()

# Set GEMINI_MODEL in .env to switch models without changing code.
MODEL = os.getenv("GEMINI_MODEL")
LABEL_FIELDS = [
    "indications_and_usage", "dosage_and_administration", "warnings",
    "adverse_reactions", "drug_interactions", "storage_and_handling",
]


def first(field, limit=1500):
    text = " ".join(field) if isinstance(field, list) else (field or "")
    return text.strip()[:limit]


def get_info(drug_name):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in environment variables.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL,
        contents=(
            f"Provide a concise summary of the drug {drug_name}, using the following fields from the FDA label: "
            f"{', '.join(LABEL_FIELDS)}. "
            "If any field is missing, indicate that it is not available. "
            "Format the output in a clear, structured manner."
            "Verify the information against reliable sources and ensure accuracy. "
        ),
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful medical information assistant.",
            temperature=0.2,
            max_output_tokens=1500,
        ),
    )

    return response.text