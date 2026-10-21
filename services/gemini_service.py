"""Optional produce-label and storage guidance integrations.

Image-based freshness output does not determine food safety, toxins, or pathogens.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PRODUCE_SCIENTIFIC_NAMES = {
    "apple": "Malus domestica",
    "banana": "Musa acuminata",
    "orange": "Citrus sinensis",
    "tomato": "Solanum lycopersicum",
    "capsicum": "Capsicum annuum",
    "bitter gourd": "Momordica charantia",
}


def _match_knowledge(produce_name: str) -> dict[str, str]:
    name_clean = str(produce_name).lower().replace("_", " ").strip()
    scientific_name = next(
        (value for name, value in PRODUCE_SCIENTIFIC_NAMES.items() if name in name_clean),
        "Horticultural Produce",
    )
    return {"scientific": scientific_name}


def generate_gemini_assessment(
    produce_name: str,
    status: str,
    confidence: float,
    freshness_score: float,
    shelf_life_days: float | None,
    temperature: float,
    humidity: float,
    gemini_api_key: str | None = None,
    image_bytes: bytes | None = None,
) -> dict:
    """Generate neutral storage guidance without treating image labels as safety findings."""
    if gemini_api_key is not None:
        api_key = gemini_api_key.strip()
    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    is_fresh = str(status).strip().lower() == "fresh"
    kb = _match_knowledge(produce_name)

    # 1. Try Google Gemini Client
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)

            prompt = f"""You are a produce storage information assistant.
Summarize this image-model output without treating it as a food-safety test:

- Produce: {produce_name} ({kb['scientific']})
- Visual classification: {status} (freshness score: {freshness_score:.1f}/100)
- App shelf-life estimate: {shelf_life_days if shelf_life_days is not None else 'not available'} days
- User-entered conditions: {temperature:.1f}°C, {humidity:.1f}% relative humidity

Inspect the attached image and describe only visible surface cues such as bruising, discoloration, or shriveling.
Do not claim texture that cannot be seen. Use the produce name, visible cues, classification, and entered conditions
to tailor the storage guidance. Recommend a cooler/warmer or drier/more humid location only when appropriate for
that produce; do not invent exact target values.
Do not certify produce as safe or unsafe. Do not infer toxins, pathogens, illness, or biological risk from the image.
Do not change the supplied shelf-life estimate or describe it as a safe-consumption window. Give one or two practical
storage steps and do not invent shelf-life values.
{{
  "verdict": "brief restatement of the supplied visual classification",
  "visible_condition": "short description of visible surface cues",
  "usable_days_summary": "state that the supplied app estimate is not a safety result",
  "safe_to_use": "Not assessed",
  "culinary_action": "state that image classification does not assess food safety",
  "biological_reactions_if_consumed": "Not assessed",
  "spoilage_pathogens": "Not assessed",
  "storage_protocol": "one or two concise, produce-specific storage recommendations",
  "risk_severity": "Not assessed"
}}
Return only raw JSON, without markdown formatting or backticks."""

            # Try Gemini models in order of preference (all confirmed available via API)
            preferred_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")
            contents = prompt
            if image_bytes:
                from io import BytesIO
                from PIL import Image, ImageOps

                with Image.open(BytesIO(image_bytes)) as uploaded_image:
                    visual_image = ImageOps.exif_transpose(uploaded_image)
                    visual_image.thumbnail((1280, 1280))
                    visual_image = visual_image.convert("RGB")
                contents = [prompt, visual_image]
            for model_id in [preferred_model, fallback_model, "gemini-2.5-flash"]:
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=contents,
                    )
                    text = response.text.strip()
                    # Clean markdown codeblocks if present
                    if text.startswith("```"):
                        text = re.sub(r"^```(?:json)?\s*", "", text)
                        text = re.sub(r"\s*```$", "", text)
                    parsed = json.loads(text)
                    parsed["source"] = f"Google Gemini ({model_id})"
                    return _enrich_report(parsed, produce_name, is_fresh, kb, shelf_life_days, temperature, humidity)
                except Exception:
                    continue
        except Exception:
            pass

    # 2. Neutral local fallback
    return _generate_local_guidance(produce_name, status, is_fresh, kb, shelf_life_days, temperature, humidity)


def _generate_local_guidance(
    produce_name: str,
    status: str,
    is_fresh: bool,
    kb: dict,
    shelf_life_days: float | None,
    temperature: float,
    humidity: float,
) -> dict:
    parsed = {
        "verdict": f"Visual model classification: {status}.",
        "visible_condition": "Image-specific visual guidance is unavailable.",
        "usable_days_summary": "",
        "safe_to_use": "Not assessed by this application.",
        "culinary_action": (
            "Image classification does not establish food safety. Inspect produce directly and follow "
            "established food-safety guidance."
        ),
        "biological_reactions_if_consumed": "Not assessed by this application.",
        "spoilage_pathogens": "Not identified or tested.",
        "storage_protocol": "Follow trusted, produce-specific storage guidance.",
        "risk_severity": "Not assessed",
        "source": "Local decision-support guidance",
    }
    return _enrich_report(parsed, produce_name, is_fresh, kb, shelf_life_days, temperature, humidity)


def _enrich_report(report: dict, produce_name: str, is_fresh: bool, kb: dict, shelf_life: float | None, temp: float, hum: float) -> dict:
    report["produce_scientific"] = kb.get("scientific", "Horticultural Specimen")
    report["inspected_temperature"] = f"{temp:.1f}°C"
    report["inspected_humidity"] = f"{hum:.1f}%"
    status = "Fresh" if is_fresh else "Stale"
    report["verdict"] = f"{produce_name}: {status} visual classification."
    report["usable_days_summary"] = (
        f"App shelf-life estimate: {shelf_life:.1f} days. This is an estimate, not a safety result."
        if shelf_life is not None
        else "No shelf-life estimate is available."
    )
    report["safe_to_use"] = "Not assessed by this application."
    report["culinary_action"] = (
        "Image classification does not establish food safety. Inspect produce directly and follow "
        "established food-safety guidance."
    )
    report["biological_reactions_if_consumed"] = "Not assessed by this application."
    report["spoilage_pathogens"] = "Not identified or tested."
    report["risk_severity"] = "Not assessed"
    storage_protocol = report.get("storage_protocol")
    if isinstance(storage_protocol, list):
        storage_protocol = " ".join(
            item.strip() for item in storage_protocol
            if isinstance(item, str) and item.strip()
        )
    if isinstance(storage_protocol, str) and storage_protocol.strip():
        report["storage_protocol"] = storage_protocol.strip()[:1000]
    elif str(report.get("source", "")).startswith("Google Gemini"):
        report["storage_protocol"] = "Gemini did not return storage guidance for this inspection."
    else:
        report["storage_protocol"] = "Follow trusted, produce-specific storage guidance."
    visible_condition = report.get("visible_condition")
    report["visible_condition"] = (
        visible_condition.strip()[:500]
        if isinstance(visible_condition, str) and visible_condition.strip()
        else "No clear surface cues were returned."
    )
    report["timing_guidance"] = (
        f"Estimated remaining shelf life: about {shelf_life:.1f} days. For best quality, plan to use it within this period."
        if shelf_life is not None and is_fresh
        else (
            f"The freshness model marked this item Stale; the {shelf_life:.1f}-day estimate is not a "
            "recommendation to consume it."
            if shelf_life is not None
            else "No remaining shelf-life estimate is available."
        )
    )
    report["safe_shelf_estimate"] = report.get("usable_days_summary", "")
    return report


def generate_batch_summary(results: list[dict], temperature: float, humidity: float, gemini_api_key: str | None = None) -> str:
    """Summarize crate batch inspection with contextual risk insights."""
    api_key = gemini_api_key if gemini_api_key is not None else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    total = len(results)
    fresh_count = sum(1 for r in results if str(r.get("prediction", "")).lower() == "fresh")
    stale_count = total - fresh_count
    fresh_pct = round(fresh_count / total * 100, 1) if total else 0.0

    fallback = (
        f"Batch visual-classification summary: {total} item(s) processed with user-entered conditions of "
        f"{temperature:.1f}°C and {humidity:.0f}% RH. The model labeled {fresh_count} Fresh ({fresh_pct}%) "
        f"and {stale_count} Stale. Inspect individual items directly; these labels do not assess food safety."
    )

    if not api_key:
        return fallback

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = (
            f"Summarize these visual-classifier counts in 2-3 concise sentences:\n"
            f"Batch stats: {total} items, {fresh_count} labeled Fresh ({fresh_pct}%), {stale_count} labeled Stale.\n"
            f"User-entered conditions: {temperature:.1f}°C, {humidity:.1f}% RH.\n"
            "Do not infer safety, contamination, pathogens, or commercial suitability from the image labels. "
            "Recommend direct inspection of flagged items. Maximum 75 words."
        )
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=prompt,
        )
        return response.text.strip()
    except Exception:
        return fallback


def identify_and_verify_produce(image_path_or_bytes, initial_guess: str = "", initial_confidence: float = 0.0, gemini_api_key: str | None = None) -> dict:
    """Request a produce-label second opinion without inventing a confidence score."""
    api_key = gemini_api_key.strip() if gemini_api_key else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

    if not api_key:
        return {
            "produce_name": initial_guess or "Produce",
            "produce_confidence": initial_confidence,
            "freshness_coverage": "Fresh/Stale classifier; fruit-specific performance not assessed",
            "verified_by_gemini": False
        }

    try:
        from google import genai
        from PIL import Image
        import io

        if isinstance(image_path_or_bytes, (str, Path)):
            img = Image.open(image_path_or_bytes).convert("RGB")
        elif isinstance(image_path_or_bytes, bytes):
            img = Image.open(io.BytesIO(image_path_or_bytes)).convert("RGB")
        else:
            img = image_path_or_bytes.convert("RGB")

        client = genai.Client(api_key=api_key)
        prompt = (
            "Examine this agricultural produce image carefully.\n"
            "Identify the specific fruit or vegetable shown in the image.\n"
            "Return valid JSON ONLY with these keys:\n"
            "{\n"
            '  "is_produce": true or false,\n'
            '  "produce_name": "Singular common name of fruit or vegetable, e.g., Apple, Banana, Orange, Tomato"\n'
            "}"
        )
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=[prompt, img]
        )
        text = response.text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        if data.get("is_produce") is True:
            name = str(data.get("produce_name", initial_guess or "Produce")).strip().title()
            if not name:
                raise ValueError("Gemini response did not include a produce name.")
            return {
                "produce_name": name,
                "produce_confidence": initial_confidence,
                "freshness_coverage": "Fresh/Stale classifier; fruit-specific performance not assessed",
                "verified_by_gemini": True
            }
    except Exception:
        pass

    return {
        "produce_name": initial_guess or "Produce",
        "produce_confidence": initial_confidence,
        "freshness_coverage": "Fresh/Stale classifier; fruit-specific performance not assessed",
        "verified_by_gemini": False
    }


def count_and_identify_produce(image_path_or_bytes, gemini_api_key: str | None = None) -> dict:
    """Uses Gemini Vision API to detect, identify, and count any fruits or vegetables in an image.
    
    Can detect and count ANY fruit or vegetable (not limited to only 3 types), and checks if the image
    actually contains produce.
    """
    if gemini_api_key is not None:
        api_key = gemini_api_key.strip()
    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return {
            "success": False,
            "error": "Gemini API key is not configured.",
            "is_produce": True,
            "items": [],
            "total_count": 0,
            "summary": "Gemini API unavailable for general counting."
        }

    try:
        from google import genai
        from PIL import Image
        import io

        if isinstance(image_path_or_bytes, (str, Path)):
            img = Image.open(image_path_or_bytes).convert("RGB")
        elif isinstance(image_path_or_bytes, bytes):
            img = Image.open(io.BytesIO(image_path_or_bytes)).convert("RGB")
        else:
            img = image_path_or_bytes.convert("RGB")

        client = genai.Client(api_key=api_key)
        prompt = (
            "Examine this image carefully.\n"
            "1. Determine whether this image contains any real fruits, vegetables, or agricultural produce. "
            "If it is a person, car, animal, gadget, furniture, background, abstract graphic, or non-food item, mark is_produce as false.\n"
            "2. If it contains fruits or vegetables, identify EVERY type visible and count how many of each item are present.\n"
            "3. Format your response strictly as valid JSON with keys:\n"
            "   - 'is_produce': boolean (true if produce is present, false otherwise)\n"
            "   - 'produce_detected': list of objects, each with 'fruit' (string name) and 'count' (integer)\n"
            "   - 'total_count': integer (total count of all produce items)\n"
            "   - 'summary': string (a crisp 1-2 sentence description of what is seen)\n"
            "Return only raw JSON, no markdown code blocks or additional text."
        )

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=[prompt, img]
        )
        text = response.text.strip()
        # Clean any markdown codefence if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        data["success"] = True
        return data
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "is_produce": True,
            "items": [],
            "total_count": 0,
            "summary": "Could not complete multimodal vision analysis."
        }


def verify_freshness_consensus(
    image_path_or_bytes,
    predicted_status: str,
    confidence: float,
    fruit_name: str = "Produce",
    gemini_api_key: str | None = None,
) -> dict:
    """Request an unbenchmarked Gemini second opinion for borderline predictions."""
    if confidence >= 85.0:
        return {
            "consensus_applied": False,
            "status": predicted_status,
            "confidence": confidence,
            "reason": f"High confidence local classification ({confidence:.1f}% >= 85.0%).",
            "source": "Local Vision Neural Net",
        }

    if gemini_api_key is not None:
        api_key = gemini_api_key.strip()
    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        return {
            "consensus_applied": False,
            "status": predicted_status,
            "confidence": confidence,
            "reason": "Borderline sample, but Gemini API key unavailable for tie-break.",
            "source": "Local Vision Neural Net (Borderline)",
        }

    try:
        from google import genai
        from PIL import Image
        import io

        if isinstance(image_path_or_bytes, (str, Path)):
            img = Image.open(image_path_or_bytes).convert("RGB")
        elif isinstance(image_path_or_bytes, bytes):
            img = Image.open(io.BytesIO(image_path_or_bytes)).convert("RGB")
        else:
            img = image_path_or_bytes.convert("RGB")

        client = genai.Client(api_key=api_key)
        prompt = (
            f"You are an expert post-harvest food quality arbiter.\n"
            f"A vision classifier analyzed this {fruit_name} image with borderline confidence ({confidence:.1f}%) "
            f"and predicted: '{predicted_status}'.\n"
            "Examine this produce image closely for any signs of mold, fungal mycelium, bacterial rot, soft decay, "
            "severe bruising, or structural collapse.\n"
            "Return valid JSON ONLY with these keys:\n"
            "{\n"
            '  "is_fresh": true or false,\n'
            '  "defect_reason": "brief explanation of visual surface findings"\n'
            "}"
        )

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=[prompt, img],
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
        is_fresh = data.get("is_fresh")
        if not isinstance(is_fresh, bool):
            raise ValueError("Gemini response must include a boolean is_fresh field.")
        new_status = "Fresh" if is_fresh else "Stale"
        return {
            "consensus_applied": True,
            "status": new_status,
            "confidence": confidence,
            "reason": data.get("defect_reason", f"Gemini second opinion suggested {new_status}."),
            "source": "Gemini Vision second opinion",
        }
    except Exception as exc:
        return {
            "consensus_applied": False,
            "status": predicted_status,
            "confidence": confidence,
            "reason": f"Consensus check fallback: {exc}",
            "source": "Local Vision Neural Net",
        }


def answer_inspection_question(question: str, context: dict, gemini_api_key: str | None = None) -> str:
    """Answers contextual user questions about a specific inspected produce sample."""
    api_key = gemini_api_key if gemini_api_key is not None else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    fruit = context.get("fruit", context.get("produce_name", "Produce"))
    status = context.get("status", context.get("prediction", "Unknown"))
    temp = context.get("temperature", 20.0)
    hum = context.get("humidity", 65.0)
    shelf_life = context.get("shelf_life_days")

    estimate = (
        f"The app's shelf-life estimate is {shelf_life} days. "
        if shelf_life is not None
        else "No shelf-life estimate is available. "
    )
    local_answer = (
        f"The image model labeled {fruit} as {status}. {estimate}"
        "This output does not assess food safety, pathogens, or toxins. Inspect the item directly and use "
        "established food-safety guidance for consumption decisions."
    )
    if not api_key:
        return local_answer

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = (
            f"You are an assistant answering a question about produce storage and an image-model result.\n"
            f"Inspection Data:\n"
            f"- Fruit: {fruit}\n"
            f"- Condition: {status}\n"
            f"- Classifier score: {context.get('confidence')}%\n"
            f"- Shelf Life: {shelf_life} days\n"
            f"- Storage: {temp}°C, {hum}% RH\n"
            f"User Question: '{question}'\n"
            f"Answer concisely in under 100 words. Describe the score as a model output, not accuracy. "
            f"Do not determine food safety or infer pathogens or toxins from the image. "
            f"For safety questions, state that the app does not assess safety."
        )
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=prompt,
        )
        return response.text.strip()
    except Exception:
        # Transparent fallback to local rule engine if API key is invalid/exhausted/offline
        return local_answer
