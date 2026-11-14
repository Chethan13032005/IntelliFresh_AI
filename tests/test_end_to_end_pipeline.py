"""Integration tests for the Streamlit model and analysis helpers."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from services.gradcam import create_gradcam


class TestStreamlitPipeline(unittest.TestCase):

    def test_fruit_detector_e2e(self):
        from streamlit_app import detect_and_annotate_fruits, load_fruit_detector

        # Verify Faster R-CNN object detector loads on device
        model, transforms, categories, device = load_fruit_detector()
        self.assertIsNotNone(model)
        self.assertIn("apple", categories)
        self.assertIn("banana", categories)
        self.assertIn("orange", categories)
        model.transform.min_size = (256,)
        model.transform.max_size = 512

        # Run inference on in-memory test image
        img = Image.new("RGB", (300, 300), color=(200, 200, 50))
        annotated, detections = detect_and_annotate_fruits(img, confidence_threshold=0.5)
        self.assertIsNotNone(annotated)
        self.assertIsInstance(detections, list)

    def test_environmental_shelf_life_modulation(self):
        from streamlit_app import estimate_shelf_life

        # 4C cold-chain should yield longer duration than 35C ambient
        cold_life = estimate_shelf_life("apple", fresh_probability=95.0, temperature=4.0, humidity=90.0)
        hot_life = estimate_shelf_life("apple", fresh_probability=95.0, temperature=35.0, humidity=50.0)
        self.assertGreater(cold_life, hot_life)


class TestGradCAM(unittest.TestCase):
    def test_large_input_overlay_is_resized_to_bound_memory(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 2, kernel_size=1),
                    torch.nn.ReLU(),
                )
                self.classifier = torch.nn.Linear(2, 2)

            def forward(self, image):
                features = self.features(image).mean(dim=(2, 3))
                return self.classifier(features)

        with tempfile.TemporaryDirectory() as folder:
            original_path = Path(folder) / "large.jpg"
            output_path = Path(folder) / "gradcam.jpg"
            Image.new("RGB", (1600, 1200), color=(120, 180, 90)).save(original_path)

            created = create_gradcam(
                TinyModel(),
                torch.rand(1, 3, 32, 32),
                class_index=0,
                original_path=original_path,
                output_path=output_path,
            )

            self.assertTrue(created)
            with Image.open(output_path) as overlay:
                self.assertEqual(overlay.size, (1280, 960))


if __name__ == "__main__":
    unittest.main()
