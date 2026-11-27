"""Flask app: upload an MRI image and get a tumor / no-tumor prediction."""
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

from common import MODEL_PATH, load_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB
ALLOWED = {".jpg", ".jpeg", ".png"}
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Run `python train.py` first.")
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH)
    return _model


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(error="Please upload an image file."), 400
    if not any(f.filename.lower().endswith(e) for e in ALLOWED):
        return jsonify(error="Only JPG and PNG images are supported."), 400
    try:
        x = load_image(f.stream)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="Could not read that file as an image."), 400
    try:
        model = get_model()
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 503
    p = float(model.predict(np.expand_dims(x, 0), verbose=0)[0][0])
    label = "tumor" if p >= 0.5 else "no_tumor"
    return jsonify(label=label, tumor_probability=round(p, 4),
                   disclaimer="Educational demo only. Not a medical device or diagnosis.")


if __name__ == "__main__":
    app.run(debug=False)
