import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import web_app
from inference import predict_image


class FakeModel:
    def predict(self, _batch, verbose=0):
        return np.array([[0.8, 0.25, 0.5]], dtype=np.float32)


class WebAppTests(unittest.TestCase):
    def setUp(self):
        web_app.app.config["TESTING"] = True
        self.client = web_app.app.test_client()
        self.config = {
            "image_size": 8,
            "classes": ["Hardhat", "Mask", "Safety Vest"],
            "threshold": 0.5,
        }

    def test_prediction_includes_probability_scores_and_threshold_status(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)

        result = predict_image(image, FakeModel(), self.config)

        for item, expected in zip(result["results"], [80.0, 25.0, 50.0]):
            self.assertAlmostEqual(item["Percentage"], expected, places=5)
        self.assertEqual(
            [item["Status"] for item in result["results"]],
            ["Present", "Not Detected", "Present"],
        )
        self.assertEqual(result["missing_ppe"], ["Mask"])

    def test_upload_renders_prediction_scores(self):
        success, encoded = cv2.imencode(
            ".png",
            np.zeros((8, 8, 3), dtype=np.uint8),
        )
        self.assertTrue(success)

        with patch(
            "web_app.get_predictor",
            return_value=(FakeModel(), self.config),
        ):
            response = self.client.post(
                "/",
                data={"image": (io.BytesIO(encoded.tobytes()), "worker.png")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Potential Missing PPE: Mask", response.data)
        self.assertIn(b"80.00%", response.data)
        self.assertIn(b"Model score: 0.8000", response.data)

    def test_homepage_explains_missing_model_artifacts(self):
        with patch("web_app.MODEL_PATH") as model_path:
            model_path.is_file.return_value = False
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"trained model is not available yet", response.data)

    def test_upload_reports_unavailable_trained_model(self):
        success, encoded = cv2.imencode(
            ".png",
            np.zeros((8, 8, 3), dtype=np.uint8),
        )
        self.assertTrue(success)

        with patch(
            "web_app.get_predictor",
            side_effect=FileNotFoundError("Run main.py first."),
        ):
            response = self.client.post(
                "/",
                data={"image": (io.BytesIO(encoded.tobytes()), "worker.png")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Run main.py first.", response.data)

    def test_rejects_non_image_file_extension(self):
        response = self.client.post(
            "/",
            data={"image": (io.BytesIO(b"not an image"), "input.txt")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Upload a JPG, PNG, or WebP image", response.data)


if __name__ == "__main__":
    unittest.main()
