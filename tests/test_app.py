import io

import numpy as np
import pytest
from PIL import Image

from common import IMG_SIZE, load_image


def png_bytes(color=128, size=(200, 180)):
    buf = io.BytesIO()
    Image.new("L", size, color).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_load_image_shape_and_range():
    x = load_image(png_bytes())
    assert x.shape == (IMG_SIZE, IMG_SIZE, 3) and x.dtype == np.float32 and 0 <= x.min() <= x.max() <= 255


@pytest.fixture()
def client(monkeypatch):
    import app as app_module

    class Fake:
        def predict(self, x, verbose=0):
            return np.array([[0.9]])

    app_module._model = Fake()
    return app_module.app.test_client()


def test_predict_ok(client):
    r = client.post("/predict", data={"image": (png_bytes(), "scan.png")}, content_type="multipart/form-data")
    d = r.get_json()
    assert r.status_code == 200 and d["label"] == "tumor" and d["tumor_probability"] == 0.9


def test_rejects_missing_file(client):
    assert client.post("/predict", data={}, content_type="multipart/form-data").status_code == 400


def test_rejects_wrong_extension(client):
    r = client.post("/predict", data={"image": (io.BytesIO(b"x"), "a.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_rejects_corrupt_image(client):
    r = client.post("/predict", data={"image": (io.BytesIO(b"not an image"), "a.png")}, content_type="multipart/form-data")
    assert r.status_code == 400
