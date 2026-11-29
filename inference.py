import json
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "models" / "PPE_Final_Model.keras"
CONFIG_PATH = BASE_DIR / "outputs" / "models" / "model_config.json"


def load_predictor():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run main.py first."
        )
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Model configuration not found at {CONFIG_PATH}. Run main.py first."
        )

    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    return model, config


def predict_image(image, model, config):
    if image is None or image.size == 0:
        raise ValueError("The uploaded file is not a valid image.")

    original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_size = config["image_size"]
    resized_image = cv2.resize(original_image, (image_size, image_size))
    input_image = np.expand_dims(resized_image, axis=0)

    probabilities = model.predict(input_image, verbose=0)[0]
    classes = config["classes"]
    threshold = float(config["threshold"])
    if len(probabilities) != len(classes):
        raise ValueError(
            "The model output does not match the PPE classes in model_config.json."
        )

    results = []
    for class_name, probability in zip(classes, probabilities):
        score = float(probability)
        results.append({
            "PPE": class_name,
            "Probability": score,
            "Percentage": score * 100,
            "Status": "Present" if score >= threshold else "Not Detected",
        })

    missing_ppe = [
        result["PPE"]
        for result in results
        if result["Status"] == "Not Detected"
    ]
    if missing_ppe:
        compliance_status = "Potential Missing PPE: " + ", ".join(missing_ppe)
    else:
        compliance_status = "All Required PPE Detected"

    return {
        "image_rgb": original_image,
        "results": results,
        "threshold": threshold,
        "compliance_status": compliance_status,
        "missing_ppe": missing_ppe,
    }
