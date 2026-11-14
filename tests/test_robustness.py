"""Robustness and edge-case tests for IntelliFresh AI.

Covers:
- Gemini API failure / no-key fallback (never fabricates success)
- Invalid / corrupted / non-image file handling
- Non-fruit / non-produce image handling
- Missing model checkpoint behaviour
- Streamlit shelf-life edge cases
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_valid_image_bytes(color=(120, 200, 80), size=(64, 64)) -> bytes:
    """Create a minimal valid JPEG in memory."""
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_corrupted_bytes() -> bytes:
    return b"\xff\xd8\xff\xe0THIS_IS_NOT_VALID_IMAGE_DATA\x00\x00"


# ---------------------------------------------------------------------------
# 1. Gemini Service – Fallback / No-API-Key Behaviour
# ---------------------------------------------------------------------------

class TestGeminiFallbackNoKey(unittest.TestCase):
    """When no API key is provided the service must return a valid local result,
    never raise an exception, and never fabricate a successful Gemini response."""

    def test_assessment_no_key_returns_dict(self):
        from services.gemini_service import generate_gemini_assessment
        result = generate_gemini_assessment(
            produce_name="apple",
            status="Stale",
            confidence=72.0,
            freshness_score=15.0,
            shelf_life_days=0.0,
            temperature=28.0,
            humidity=80.0,
            gemini_api_key="",           # explicitly empty
        )
        self.assertIsInstance(result, dict)
        self.assertIn("verdict", result)
        self.assertIn("safe_to_use", result)
        self.assertIn("risk_severity", result)
        # Must NOT claim Gemini responded when no key was provided
        source = result.get("source", "")
        self.assertNotIn("Google Gemini", source, msg="Should not claim Gemini when no key given")

    def test_assessment_fresh_no_key(self):
        from services.gemini_service import generate_gemini_assessment
        result = generate_gemini_assessment(
            produce_name="banana",
            status="Fresh",
            confidence=94.0,
            freshness_score=88.0,
            shelf_life_days=5.0,
            temperature=14.0,
            humidity=85.0,
            gemini_api_key="",
        )
        self.assertEqual(result.get("risk_severity"), "Not assessed")
        self.assertEqual(result.get("safe_to_use"), "Not assessed by this application.")
        self.assertIn("not a safety result", result.get("usable_days_summary", ""))

    def test_gemini_storage_guidance_is_preserved(self):
        from services.gemini_service import generate_gemini_assessment

        captured_contents = []

        def fake_generate_content(**kwargs):
            captured_contents.append(kwargs["contents"])
            return SimpleNamespace(
                text=(
                    '{"visible_condition": "A dark bruise is visible on the apple.", '
                    '"storage_protocol": "Move the apples to a cooler place and check them daily."}'
                )
            )

        fake_genai = SimpleNamespace(
            Client=lambda api_key: SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=fake_generate_content
                )
            )
        )
        fake_google = ModuleType("google")
        fake_google.genai = fake_genai

        with patch.dict(sys.modules, {"google": fake_google}):
            result = generate_gemini_assessment(
                produce_name="apple",
                status="Fresh",
                confidence=90.0,
                freshness_score=90.0,
                shelf_life_days=5.0,
                temperature=24.0,
                humidity=70.0,
                gemini_api_key="test-key",
                image_bytes=_make_valid_image_bytes(),
            )

        self.assertEqual(
            result["storage_protocol"],
            "Move the apples to a cooler place and check them daily.",
        )
        self.assertEqual(
            result["visible_condition"],
            "A dark bruise is visible on the apple.",
        )
        self.assertIsInstance(captured_contents[0], list)
        self.assertEqual(len(captured_contents[0]), 2)
        self.assertIsInstance(captured_contents[0][1], Image.Image)
        self.assertEqual(
            result["timing_guidance"],
            "Estimated remaining shelf life: about 5.0 days. For best quality, plan to use it within this period.",
        )
        self.assertTrue(result["source"].startswith("Google Gemini"))

    def test_assessment_stale_does_not_claim_food_safety_or_pathogens(self):
        from services.gemini_service import generate_gemini_assessment
        result = generate_gemini_assessment(
            produce_name="apple",
            status="Stale",
            confidence=72.0,
            freshness_score=15.0,
            shelf_life_days=0.0,
            temperature=28.0,
            humidity=80.0,
            gemini_api_key="",
        )
        self.assertEqual(result.get("safe_to_use"), "Not assessed by this application.")
        self.assertEqual(result.get("risk_severity"), "Not assessed")
        self.assertEqual(result.get("spoilage_pathogens"), "Not identified or tested.")
        self.assertNotIn("HAZARDOUS", result.get("verdict", ""))

    def test_consensus_does_not_use_gemini_self_reported_confidence(self):
        from services.gemini_service import verify_freshness_consensus

        fake_genai = SimpleNamespace(
            Client=lambda api_key: SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=lambda **kwargs: SimpleNamespace(
                        text='{"is_fresh": false, "confidence": 99.0, "defect_reason": "visible decay"}'
                    )
                )
            )
        )
        fake_google = ModuleType("google")
        fake_google.genai = fake_genai

        with patch.dict(sys.modules, {"google": fake_google}):
            result = verify_freshness_consensus(
                Image.new("RGB", (8, 8)),
                predicted_status="Fresh",
                confidence=70.0,
                gemini_api_key="test-key",
            )

        self.assertTrue(result["consensus_applied"])
        self.assertEqual(result["status"], "Stale")
        self.assertEqual(result["confidence"], 70.0)

    def test_produce_filename_does_not_override_image_prediction(self):
        from services.gemini_service import identify_and_verify_produce

        result = identify_and_verify_produce(
            "banana-labelled-file.jpg",
            initial_guess="Pear",
            initial_confidence=41.0,
            gemini_api_key="",
        )

        self.assertEqual(result["produce_name"], "Pear")
        self.assertEqual(result["produce_confidence"], 41.0)

    def test_batch_summary_no_key_returns_string(self):
        from services.gemini_service import generate_batch_summary
        items = [
            {"prediction": "Fresh", "fruit": "Orange"},
            {"prediction": "Stale", "fruit": "Tomato"},
        ]
        summary = generate_batch_summary(items, 22.0, 70.0, gemini_api_key="")
        self.assertIsInstance(summary, str)
        self.assertGreater(len(summary), 20)
        self.assertIn("Batch visual-classification summary", summary)

    def test_answer_question_no_key_returns_contextual_string(self):
        from services.gemini_service import answer_inspection_question
        ctx = {
            "fruit": "Mango",
            "status": "Fresh",
            "confidence": 91.0,
            "temperature": 20.0,
            "humidity": 65.0,
            "shelf_life_days": 6.0,
        }
        answer = answer_inspection_question("Is it safe?", ctx, gemini_api_key="")
        self.assertIsInstance(answer, str)
        self.assertIn("Mango", answer)

    def test_gemini_invalid_key_falls_back_gracefully(self):
        """An invalid key must not raise; fallback must still return valid data."""
        from services.gemini_service import generate_gemini_assessment
        result = generate_gemini_assessment(
            produce_name="orange",
            status="Stale",
            confidence=55.0,
            freshness_score=20.0,
            shelf_life_days=0.5,
            temperature=30.0,
            humidity=90.0,
            gemini_api_key="INVALID_KEY_THAT_SHOULD_FAIL",
        )
        self.assertIsInstance(result, dict)
        self.assertIn("verdict", result)


class TestPdfConsumptionGuidance(unittest.TestCase):
    def test_stale_result_recommends_avoiding_spoiled_produce(self):
        from services.pdf_generator import _consumption_guidance

        guidance = _consumption_guidance("Stale")
        self.assertIn("Consumption is not recommended", guidance)
        self.assertIn("moldy", guidance)

    def test_fresh_result_still_requires_direct_inspection(self):
        from services.pdf_generator import _consumption_guidance

        guidance = _consumption_guidance("Fresh")
        self.assertIn("inspect it directly", guidance)

    def test_pdf_builds_with_dynamic_image_and_storage_guidance(self):
        from services.pdf_generator import generate_pdf_report

        report = generate_pdf_report(
            {
                "status": "Stale",
                "fruit": "Apple",
                "confidence": 82.0,
                "freshness_score": 24.0,
                "shelf_life_days": 1.2,
                "model_mode": "Dual Vision",
                "image_bytes": None,
                "gradcam_bytes": None,
            },
            {
                "verdict": "Apple: Stale visual classification.",
                "visible_condition": "A bruised patch is visible.",
                "timing_guidance": "Prioritize this item for quality.",
                "storage_protocol": "Move it to a cooler storage location.",
                "source": "Google Gemini (test)",
            },
            temperature=25.0,
            humidity=75.0,
        )

        self.assertTrue(report.startswith(b"%PDF-"))


# ---------------------------------------------------------------------------
# 2. Invalid / Corrupted / Non-Image File Handling
# ---------------------------------------------------------------------------

class TestInvalidImageHandling(unittest.TestCase):
    def _predictor(self):
        from services.predictor import FreshnessPredictor
        # Point to a non-existent model so load fails gracefully
        return FreshnessPredictor("/nonexistent/model.pth")

    def test_non_image_bytes_raises_on_predict(self):
        from services.predictor import FreshnessPredictor, ModelUnavailableError
        predictor = self._predictor()
        # Model is unavailable, so predict must raise ModelUnavailableError
        with self.assertRaises(ModelUnavailableError):
            predictor.predict(io.BytesIO(b"not an image"))

    def test_missing_model_load_error_message(self):
        from services.predictor import FreshnessPredictor
        predictor = FreshnessPredictor("/nonexistent/model.pth")
        self.assertFalse(predictor.available)
        self.assertIsNotNone(predictor.load_error)
        self.assertIn("not found", predictor.load_error.lower())

    def test_explicit_resolved_model_path_is_not_overridden_by_environment(self):
        from services.predictor import FreshnessPredictor

        model_path = Path(tempfile.gettempdir()) / "intellifresh-explicit-missing-model.pth"
        with patch.dict(os.environ, {"FRESHNESS_MODEL_PATH": "missing-candidate.pth"}):
            predictor = FreshnessPredictor(model_path)

        self.assertEqual(predictor.model_path, model_path)
        self.assertIn(str(model_path), predictor.load_error)

    def test_corrupted_image_raises_pil_error(self):
        """PIL must raise an error when fed corrupted bytes, not silently succeed."""
        from PIL import UnidentifiedImageError
        corrupted = _make_corrupted_bytes()
        with self.assertRaises((UnidentifiedImageError, OSError)):
            Image.open(io.BytesIO(corrupted)).verify()

    def test_valid_image_opens_cleanly(self):
        valid = _make_valid_image_bytes()
        img = Image.open(io.BytesIO(valid))
        self.assertEqual(img.mode, "RGB")

    def test_zero_byte_file_raises(self):
        from PIL import UnidentifiedImageError
        with self.assertRaises((UnidentifiedImageError, OSError)):
            Image.open(io.BytesIO(b"")).verify()


# ---------------------------------------------------------------------------
# 3. Non-Fruit / Non-Produce Image – Low-Confidence Warning
# ---------------------------------------------------------------------------

class TestNonFruitHandling(unittest.TestCase):
    def test_produce_predictor_unavailable_returns_safe_fallback(self):
        from services.predictor import ProducePredictor
        predictor = ProducePredictor("/nonexistent/model.pth", "/nonexistent/config.json")
        self.assertFalse(predictor.available)
        # predict must return fallback, not raise
        result = predictor.predict(Image.new("RGB", (64, 64), color=(128, 128, 128)))
        self.assertEqual(result["produce_name"], "Unavailable")
        self.assertEqual(result["produce_confidence"], 0.0)


# ---------------------------------------------------------------------------
# 4. Missing Checkpoint – quality_engine / visual_prototype Fallback
# ---------------------------------------------------------------------------

class TestMissingCheckpoint(unittest.TestCase):
    def test_model_status_without_checkpoint(self):
        """quality_engine must report loaded=False when artifact is missing."""
        import quality_engine
        # Reset cached runtime so the env override takes effect
        quality_engine._runtime = None
        old_env = os.environ.get("MODEL_CHECKPOINT")
        os.environ["MODEL_CHECKPOINT"] = "/nonexistent/multimodal.pt"
        try:
            status = quality_engine.model_status()
            self.assertFalse(status["loaded"])
            self.assertIsNone(status["checkpoint"])
            self.assertEqual(status["mode"], "visual_prototype")
        finally:
            quality_engine._runtime = None
            if old_env is None:
                os.environ.pop("MODEL_CHECKPOINT", None)
            else:
                os.environ["MODEL_CHECKPOINT"] = old_env

    def test_trained_checkpoint_uses_weights_only_loading(self):
        import torch
        import quality_engine

        class FakeModel:
            def load_state_dict(self, state):
                self.state = state

            def to(self, _device):
                return self

            def eval(self):
                return self

        fake_model = FakeModel()
        with tempfile.TemporaryDirectory() as folder:
            checkpoint_path = Path(folder) / "multimodal.pt"
            torch.save({
                "model_state": {"weight": torch.ones(1)},
                "classes": ["apple_fresh"],
                "environment_stats": {"mean": [20.0, 65.0], "std": [1.0, 1.0]},
            }, checkpoint_path)
            quality_engine._runtime = None
            try:
                with (
                    patch.dict(os.environ, {"MODEL_CHECKPOINT": str(checkpoint_path)}),
                    patch("multimodal_model.MultimodalResNet50", return_value=fake_model),
                    patch("dataset.transforms_for", return_value="test_transform"),
                    patch("torch.load", wraps=torch.load) as load_checkpoint,
                ):
                    runtime = quality_engine._load_runtime()

                self.assertTrue(load_checkpoint.call_args.kwargs["weights_only"])
                self.assertEqual(runtime["classes"], ["apple_fresh"])
                self.assertEqual(fake_model.state["weight"].item(), 1.0)
            finally:
                quality_engine._runtime = None

    def test_visual_fallback_returns_valid_dict(self):
        from quality_engine import _visual_fallback
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(_make_valid_image_bytes())
            tmp_path = f.name
        try:
            result = _visual_fallback(tmp_path, temperature=22.0, humidity=68.0)
            self.assertEqual(result["status"], "Prototype")
            self.assertIsNone(result["shelf_life_days"])
            self.assertIn("freshness_score", result)
            self.assertIn("disclaimer", result)
            self.assertNotIn("trained", result["shelf_life_source"])
        finally:
            Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 5. Batch Processing Edge Cases
# ---------------------------------------------------------------------------

class TestBatchEdgeCases(unittest.TestCase):
    def test_shelf_life_batch_various_conditions(self):
        """shelf-life must be monotonically sensitive to freshness_score and temperature."""
        from streamlit_app import estimate_shelf_life
        # Fresh + cold → longest life
        cold_fresh = estimate_shelf_life("apple", 95.0, 4.0, 90.0)
        # Fresh + warm → shorter
        warm_fresh = estimate_shelf_life("apple", 95.0, 30.0, 90.0)
        # Stale + warm → shortest
        warm_stale = estimate_shelf_life("apple", 5.0, 30.0, 90.0)
        self.assertGreater(cold_fresh, warm_fresh)
        self.assertGreater(warm_fresh, warm_stale)

    def test_shelf_life_unknown_produce_uses_default_baseline(self):
        from streamlit_app import estimate_shelf_life
        # Unknown produce must not raise, must return a sensible positive value
        result = estimate_shelf_life("dragonfruit_exotic", 80.0, 20.0, 65.0)
        self.assertGreater(result, 0.0)
        self.assertLessEqual(result, 60.0)

    def test_shelf_life_zero_freshness_gives_minimum(self):
        from streamlit_app import estimate_shelf_life
        result = estimate_shelf_life("banana", 0.0, 20.0, 65.0)
        self.assertGreaterEqual(result, 0.1)

    def test_estimate_shelf_life_clamps_extreme_temperature(self):
        from streamlit_app import estimate_shelf_life
        # Extreme cold should still produce a valid result (clamped to [0.1, 60])
        result = estimate_shelf_life("tomato", 90.0, -20.0, 70.0)
        self.assertGreaterEqual(result, 0.1)
        self.assertLessEqual(result, 60.0)


# ---------------------------------------------------------------------------
# 6. Evaluator Utility Functions
# ---------------------------------------------------------------------------

class TestEvaluatorEdgeCases(unittest.TestCase):
    def test_evaluate_predictions_all_correct(self):
        from services.evaluator import evaluate_predictions
        result = evaluate_predictions([0, 0, 1, 1], [0, 0, 1, 1])
        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_f1"], 1.0)

    def test_evaluate_predictions_all_wrong(self):
        from services.evaluator import evaluate_predictions
        result = evaluate_predictions([0, 0, 1, 1], [1, 1, 0, 0])
        self.assertAlmostEqual(result["accuracy"], 0.0)

    def test_evaluate_shelf_life_regression_marked_synthetic(self):
        from services.evaluator import evaluate_shelf_life_regression
        result = evaluate_shelf_life_regression([5.0, 10.0, 3.0], [5.1, 9.8, 3.2])
        self.assertTrue(result["is_synthetic"])   # default target_type is synthetic
        self.assertIn("mae", result)
        self.assertIn("rmse", result)

    def test_evaluate_shelf_life_regression_observed(self):
        from services.evaluator import evaluate_shelf_life_regression
        result = evaluate_shelf_life_regression(
            [5.0, 10.0], [5.0, 10.0],
            target_type="observed_sensor_experiments"
        )
        self.assertFalse(result["is_synthetic"])
        self.assertAlmostEqual(result["mae"], 0.0)


if __name__ == "__main__":
    unittest.main()
