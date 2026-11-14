"""Comprehensive test suite for IntelliFresh AI application & models.

Validates:
1. Multimodal ResNet50 architecture dimensions (2048 + 32 = 2080 -> 24 classes, 1-d shelf-life).
2. Image preprocessing and tensor shapes.
3. Environmental parameter normalization and boundary validation.
4. Shelf-life indicative calculation logic.
5. Model evaluation and Gemini service fallbacks.
"""
import unittest
import torch

from multimodal_model import MultimodalResNet50, ImageOnlyResNet50, DEFAULT_CLASSES


class TestMultimodalArchitecture(unittest.TestCase):
    def test_dimensions(self):
        model = MultimodalResNet50(num_classes=24, pretrained=False)
        self.assertEqual(model.image_feature_dim, 2048)
        self.assertEqual(model.environment_feature_dim, 32)
        self.assertEqual(model.fusion_feature_dim, 2080)
        self.assertEqual(len(DEFAULT_CLASSES), 24)

    def test_forward_pass(self):
        model = MultimodalResNet50(num_classes=24, pretrained=False)
        dummy_image = torch.randn(2, 3, 224, 224)
        dummy_env = torch.randn(2, 2)
        output = model(dummy_image, dummy_env)
        
        self.assertIn("logits", output)
        self.assertIn("shelf_life", output)
        self.assertIn("features", output)
        self.assertEqual(output["logits"].shape, (2, 24))
        self.assertEqual(output["shelf_life"].shape, (2,))
        self.assertEqual(output["features"].shape, (2, 2080))

    def test_image_only_baseline(self):
        model = ImageOnlyResNet50(num_classes=24, pretrained=False)
        dummy_image = torch.randn(2, 3, 224, 224)
        output = model(dummy_image)
        self.assertEqual(output["logits"].shape, (2, 24))
        self.assertEqual(output["shelf_life"].shape, (2,))
        self.assertEqual(output["features"].shape, (2, 2048))


class TestShelfLifeLogic(unittest.TestCase):
    def test_shelf_life_fresh_vs_stale(self):
        from streamlit_app import estimate_shelf_life
        fresh_days = estimate_shelf_life("apple", 95.0, 4.0, 90.0)
        stale_days = estimate_shelf_life("apple", 5.0, 4.0, 90.0)
        self.assertGreater(fresh_days, stale_days)

    def test_shelf_life_temperature_effect(self):
        from streamlit_app import estimate_shelf_life
        cold_chain = estimate_shelf_life("banana", 90.0, 13.0, 85.0)
        hot_ambient = estimate_shelf_life("banana", 90.0, 35.0, 85.0)
        self.assertGreater(cold_chain, hot_ambient)

    def test_boundary_clamping(self):
        from streamlit_app import estimate_shelf_life
        days = estimate_shelf_life("unknown_fruit", 100.0, -10.0, 100.0)
        self.assertGreaterEqual(days, 0.1)
        self.assertLessEqual(days, 60.0)


class TestEvaluatorAndLLMServices(unittest.TestCase):
    def test_baseline_metrics_loading(self):
        from services.evaluator import get_freshness_baseline_metrics, get_training_history
        metrics = get_freshness_baseline_metrics()
        self.assertIsNotNone(metrics)
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("confusion_matrix", metrics)
        history = get_training_history()
        self.assertTrue(len(history) > 0)
        self.assertIn("epoch", history[0])

    def test_evaluate_predictions_function(self):
        from services.evaluator import evaluate_predictions
        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 1, 1]
        res = evaluate_predictions(y_true, y_pred)
        self.assertEqual(res["sample_count"], 4)
        self.assertEqual(res["accuracy"], 0.75)

    def test_evaluate_regression_function(self):
        from services.evaluator import evaluate_shelf_life_regression
        y_true = [10.0, 5.0, 2.0]
        y_pred = [9.5, 5.2, 2.1]
        res = evaluate_shelf_life_regression(y_true, y_pred, target_type="synthetic_development_targets")
        self.assertTrue(res["is_synthetic"])
        self.assertLess(res["mae"], 0.6)

    def test_gemini_batch_summary_fallback(self):
        from services.gemini_service import generate_batch_summary
        batch_items = [
            {"prediction": "Fresh", "fruit": "Apple"},
            {"prediction": "Stale", "fruit": "Banana"},
        ]
        # Test fallback behavior when no API key is passed
        summary = generate_batch_summary(batch_items, 20.0, 65.0, gemini_api_key="")
        self.assertIn("Batch visual-classification summary", summary)
        self.assertIn("inspect", summary.lower())

    def test_local_recommendation_does_not_infer_food_safety(self):
        from recommendation import recommendation_for
        from unittest.mock import patch

        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            text, source = recommendation_for(
                {"fruit": "Apple", "status": "Stale", "shelf_life_days": 0.1},
                temperature=20.0,
                humidity=65.0,
            )

        self.assertIn("visual classification, not a safety test", text)
        self.assertIn("cannot assess pathogens or toxins", text)
        self.assertEqual(source, "Local decision-support guidance")

    def test_gemini_assistant_question_fallback(self):
        from services.gemini_service import answer_inspection_question
        context = {
            "fruit": "Orange",
            "status": "Fresh",
            "confidence": 92.5,
            "temperature": 15.0,
            "humidity": 70.0,
            "shelf_life_days": 12.0,
        }
        # Test fallback behavior when no API key is passed
        answer = answer_inspection_question("How long will it last?", context, gemini_api_key="")
        self.assertIn("Orange", answer)
        self.assertIn("12.0 days", answer)


if __name__ == "__main__":
    unittest.main()
