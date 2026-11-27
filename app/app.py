"""SdermoAI — Flask app for skin lesion screening support (ResNet-50 + Grad-CAM + personalized guidance).

    python app/app.py    ->  http://127.0.0.1:5050   (port 5000 is taken by macOS AirPlay)
"""
import base64
import io
import os
import re
import sys
import uuid

import numpy as np
from flask import Flask, abort, g, jsonify, redirect, render_template, request, send_file, url_for
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tensorflow as tf  # noqa: E402

import insights  # noqa: E402
from history import History, fmt_time  # noqa: E402
from src.config import CFG, CLASSES  # noqa: E402
from src.data import image_bytes_to_model_input  # noqa: E402
from src.gradcam import gradcam, make_gradcam_model, overlay  # noqa: E402
from src.model import arch_of  # noqa: E402
from src.recommend import PROFILE_KEYS, RULES, recommend  # noqa: E402

MODEL_PATH = os.environ.get("SKIN_MODEL_PATH", CFG["app"]["model_file"])
MODEL_NAME = os.path.splitext(os.path.basename(MODEL_PATH))[0]
MODEL_LABEL = {"efficientnet": "EfficientNetB0", "resnet50": "ResNet-50"}[arch_of(MODEL_NAME)]
ALLOWED = {"jpg", "jpeg", "png"}
MAX_PIXELS = 40_000_000  # rejects decompression bombs before decoding
NOTICE = "Our model is trained on dermoscopic images. Predictions from ordinary phone photographs may be less reliable."

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = CFG["app"]["max_upload_mb"] * 1024 * 1024
history = History(os.environ.get("SKIN_HISTORY_DIR", CFG["paths"]["history_dir"]))
# shared server: every visitor gets an anonymous cookie id and sees only their own history
PUBLIC_DEMO = os.environ.get("SKIN_PUBLIC_DEMO") == "1"
_VISITOR = re.compile(r"^[0-9a-f]{32}$")

MODEL = GRAD_MODEL = None
if os.path.exists(MODEL_PATH):
    MODEL = tf.keras.models.load_model(MODEL_PATH)
    GRAD_MODEL = make_gradcam_model(MODEL, MODEL_NAME)
    print("loaded", MODEL_PATH)
else:
    print("model not found:", MODEL_PATH)


class InputError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


@app.context_processor
def common():
    return {"disclaimer": RULES["disclaimer"], "model_label": MODEL_LABEL, "notice": NOTICE,
            "class_names": CFG["class_names"], "fmt_time": fmt_time}


def visitor():
    """Owner id for the history; None on a local install (one user)."""
    if not PUBLIC_DEMO:
        return None
    vid = request.cookies.get("visitor", "")
    if not _VISITOR.match(vid):
        vid = g.setdefault("new_visitor", uuid.uuid4().hex)
    return vid


@app.after_request
def remember_visitor(resp):
    if "new_visitor" in g:
        # SameSite=None + Partitioned so the cookie also works inside the Hugging Face page frame
        resp.set_cookie("visitor", g.new_visitor, max_age=30 * 24 * 3600, httponly=True,
                        secure=True, samesite="None", partitioned=True)
    return resp


def error(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code


def run_inference():
    """Validate the upload, run the model and the recommendation engine."""
    f = request.files.get("image")
    if f is None or f.filename == "":
        raise InputError("Please choose an image file.")
    if f.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        raise InputError("Only JPG and PNG images are allowed.")
    raw = f.read()
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            size = probe.size
            probe.verify()
    except Image.DecompressionBombError:
        raise InputError("Image resolution is too large (maximum 40 megapixels).")
    except Exception:
        raise InputError("This file is not a valid image.")
    if size[0] * size[1] > MAX_PIXELS:
        raise InputError("Image resolution is too large (maximum 40 megapixels).")
    try:
        img = image_bytes_to_model_input(raw)
    except Exception:
        raise InputError("This file is not a valid image.")
    if MODEL is None:
        raise InputError("Model is not loaded on the server.", 503)

    cam, probs = gradcam(GRAD_MODEL, img, MODEL_NAME)
    idx = int(np.argmax(probs))
    order = np.argsort(probs)[::-1]
    profile = {k: request.form.get(k, "") for k in PROFILE_KEYS}
    rec = recommend(CLASSES[idx], float(probs[idx]), profile)
    result = {
        "model": MODEL_LABEL,
        "run": MODEL_NAME,
        "class": CLASSES[idx],
        "full_name": CFG["class_names"][CLASSES[idx]],
        "confidence": float(probs[idx]),
        "top3": [{"class": CLASSES[i], "full_name": CFG["class_names"][CLASSES[i]], "prob": float(probs[i])}
                 for i in order[:3]],
        "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
        "risk": rec["risk"],
        "recommendation": rec,
        "disclaimer": RULES["disclaimer"],
    }
    return result, raw, img, cam


@app.errorhandler(InputError)
def input_error(e):
    return error(str(e), e.code)


@app.errorhandler(413)
def too_large(_):
    return error(f"File is too large. Maximum size is {CFG['app']['max_upload_mb']} MB.", 413)


@app.route("/predict", methods=["POST"])
def predict():
    """Stateless JSON API (nothing is stored)."""
    result, _, img, cam = run_inference()
    buf = io.BytesIO()
    Image.fromarray(overlay(img, cam)).save(buf, format="PNG")
    return jsonify(ok=True, gradcam_png=base64.b64encode(buf.getvalue()).decode(), **result)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Run an analysis and keep it in the local history."""
    result, raw, img, cam = run_inference()
    result["_cam"] = cam
    rid = history.save(result, raw, img, overlay(img, cam), owner=visitor())
    return jsonify(ok=True, id=rid, url=url_for("analysis", rid=rid))


@app.route("/")
def dashboard():
    records = history.all(visitor())
    return render_template("dashboard.html", page="dashboard", records=records[:3], total=len(records),
                           data=insights.load(MODEL_NAME))


@app.route("/analyze")
def analyze():
    return render_template("analyze.html", page="analyze", profile_options=RULES["profile_options"],
                           max_mb=CFG["app"]["max_upload_mb"])


def _record_or_404(rid):
    rec = history.get(rid)
    if rec is None:
        abort(404)
    return rec


@app.route("/analysis/<rid>")
def analysis(rid):
    return render_template("result.html", page="analyze", r=_record_or_404(rid),
                           options=RULES["profile_options"])


@app.route("/analysis/<rid>/guidance")
def analysis_guidance(rid):
    return render_template("guidance.html", page="guidance", r=_record_or_404(rid),
                           options=RULES["profile_options"])


@app.route("/guidance")
def guidance():
    records = history.all(visitor())
    if records:
        return redirect(url_for("analysis_guidance", rid=records[0]["id"]))
    return render_template("guidance.html", page="guidance", r=None)


@app.route("/history")
def history_page():
    return render_template("history.html", page="history", records=history.all(visitor()))


@app.route("/history/<rid>/<name>")
def history_file(rid, name):
    try:
        path = history.file_path(rid, name)
    except KeyError:
        abort(404)
    if not os.path.exists(path):
        abort(404)
    return send_file(path, max_age=0)


@app.route("/history/<rid>/delete", methods=["POST"])
def history_delete(rid):
    try:
        history.delete(rid, visitor())
    except KeyError:
        abort(404)
    return redirect(url_for("history_page"))


@app.route("/history/clear", methods=["POST"])
def history_clear():
    history.clear(visitor())
    return redirect(url_for("history_page"))


@app.route("/insights")
def insights_page():
    return render_template("insights.html", page="insights", data=insights.load(MODEL_NAME))


@app.route("/results-figure/<name>")
def results_figure(name):
    allowed = {"gradcam_grid": os.path.join(insights.RES, "gradcam", f"{MODEL_NAME}_gradcam_grid.png"),
               "class_distribution": os.path.join(insights.RES, "class_distribution.png")}
    if name not in allowed or not os.path.exists(allowed[name]):
        abort(404)
    return send_file(allowed[name])


@app.route("/about")
def about():
    return render_template("about.html", page="about", data=insights.load(MODEL_NAME))


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith(("/api/", "/predict")):
        return error("Not found.", 404)
    return render_template("404.html", page=None), 404


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5050)), debug=False)
