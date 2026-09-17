"""Optional Gemini storage guidance with a local decision-support fallback."""
from __future__ import annotations

import json
import os
from dotenv import load_dotenv

load_dotenv()


def recommendation_for(
    result: dict,
    temperature: float,
    humidity: float,
    api_key: str | None = None,
) -> tuple[str, str]:
    fallback = _local_recommendation(result, temperature, humidity)
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return fallback, "Local decision-support guidance"

    try:
        from google import genai
        client = genai.Client(api_key=key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

        prompt = (
            "You are a produce storage information assistant. Give a concise response with two labelled parts:\n"
            "Reason: restate the visual model label and explain that the shelf-life value is an estimate.\n"
            "Recommendation: give general storage guidance. Do not infer food safety, pathogens, toxins, "
            "or whether the produce is safe to consume from an image. Use no more than 85 words.\n"
            f"Produce Data: Fruit: {result.get('fruit', result.get('produce_name'))}, Quality: {result.get('status')}, "
            f"Freshness: {result.get('freshness_score')}%, Shelf Life: {result.get('shelf_life_days')} days, "
            f"Temperature: {temperature}°C, Relative Humidity: {humidity}%"
        )

        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )
        return response.text.strip(), f"Google Gemini ({model})"
    except Exception:
        return fallback, "Local decision-support guidance"


def _local_recommendation(result: dict, temperature: float, humidity: float) -> str:
    days = result.get("shelf_life_days")
    shelf_life_source = result.get("shelf_life_source")
    status = str(result.get("status", "")).lower()
    fruit = str(result.get("fruit", result.get("produce_name", "Produce"))).title()

    if "stale" in status or "rotten" in status:
        return (
            f"Reason: The image model labeled {fruit} as {status}; this is a visual classification, not a safety test.\n"
            f"Recommendation: Inspect the item directly and follow established food-safety and handling guidance. "
            f"The model cannot assess pathogens or toxins."
        )

    estimate_kind = (
        "trained-model estimate"
        if shelf_life_source == "trained_regression"
        else "rule-based estimate"
    )
    estimate_note = f"The app's {estimate_kind} is {float(days):.1f} days. " if days is not None else ""
    return (
        f"Reason: The image model labeled {fruit} as {status or 'unknown'}. "
        f"{estimate_note}This output does not assess food safety.\n"
        f"Recommendation: Use reliable, produce-specific storage guidance and inspect the item directly."
    )
