import base64
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference import CONFIG_PATH, MODEL_PATH, load_predictor, predict_image


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def get_predictor():
    # Reload after replacing either artifact during retraining.
    try:
        model_stat = MODEL_PATH.stat()
        config_stat = CONFIG_PATH.stat()
    except FileNotFoundError:
        return load_predictor()
    return load_cached_predictor(
        (model_stat.st_mtime_ns, model_stat.st_size),
        (config_stat.st_mtime_ns, config_stat.st_size),
    )


@lru_cache(maxsize=1)
def load_cached_predictor(_model_version, _config_version):
    return load_predictor()


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    return render_template(
        "index.html",
        error="Image is too large. Please upload an image smaller than 10 MB.",
        model_ready=MODEL_PATH.is_file() and CONFIG_PATH.is_file(),
    ), 413


@app.route("/", methods=["GET", "POST"])
def index():
    model_ready = MODEL_PATH.is_file() and CONFIG_PATH.is_file()
    result = None
    error = None
    status_code = 200

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if uploaded_file is None or not uploaded_file.filename:
            error = "Choose an image file to analyze."
            status_code = 400
        elif Path(uploaded_file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            error = "Upload a JPG, PNG, or WebP image."
            status_code = 400
        else:
            encoded_image = uploaded_file.read()
            image = cv2.imdecode(
                np.frombuffer(encoded_image, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                error = "The uploaded file could not be decoded as an image."
                status_code = 400
            else:
                try:
                    model, config = get_predictor()
                except FileNotFoundError as exc:
                    error = str(exc)
                    status_code = 503
                else:
                    prediction = predict_image(image, model, config)
                    success, preview = cv2.imencode(".png", image)
                    if not success:
                        raise RuntimeError("Unable to create an image preview.")
                    prediction["preview"] = base64.b64encode(
                        preview.tobytes()
                    ).decode("ascii")
                    result = prediction

    return render_template(
        "index.html",
        error=error,
        result=result,
        model_ready=model_ready,
    ), status_code


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
