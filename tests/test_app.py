"""Flask route tests (pages, JSON APIs, local history). History goes to a temporary folder."""
import io
import os
import sys
import tempfile

import numpy as np
import pytest
from PIL import Image

os.environ["SKIN_HISTORY_DIR"] = tempfile.mkdtemp(prefix="sdermoai_test_history_")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
import app as webapp  # noqa: E402

client = webapp.app.test_client()
DISCLAIMER = "This application is an academic research prototype"
has_model = pytest.mark.skipif(webapp.MODEL is None, reason="trained model not available")


def _jpg_bytes():
    arr = (np.random.RandomState(0).rand(300, 300, 3) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    buf.seek(0)
    return buf


@pytest.mark.parametrize("url", ["/", "/analyze", "/history", "/guidance", "/insights", "/about"])
def test_pages_load_with_disclaimer_and_navigation(url):
    r = client.get(url)
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert DISCLAIMER in html
    for label in ["Dashboard", "Skin Analysis", "Analysis History", "Personalized Guidance", "Model Insights", "About Project"]:
        assert label in html
    assert "· SdermoAI</title>" in html and 'class="brand-name">SdermoAI<' in html
    assert "Intelligent Skin Analysis" in html and "DermaAI" not in html and "Sdermo AI" not in html


def test_analyze_page_has_notice_and_optional_profile():
    html = client.get("/analyze").get_data(as_text=True)
    assert webapp.NOTICE in html
    for key in webapp.PROFILE_KEYS:
        assert f'name="{key}"' in html
    assert "not</strong> inputs" in html


def test_insights_shows_real_metrics():
    data = webapp.insights.load(webapp.MODEL_NAME)
    if data is None:
        pytest.skip("results not available")
    html = client.get("/insights").get_data(as_text=True)
    assert f"{data['metrics']['accuracy']:.3f}" in html
    assert f"{data['metrics']['macro_f1']:.3f}" in html
    assert "98.6" not in html


def test_unknown_pages_and_records_return_404():
    assert client.get("/nope").status_code == 404
    assert client.get("/analysis/000000000000").status_code == 404
    assert client.get("/analysis/../../etc").status_code == 404
    assert client.get("/history/000000000000/record.json").status_code == 404


@pytest.mark.parametrize("endpoint", ["/predict", "/api/analyze"])
def test_input_errors(endpoint):
    r = client.post(endpoint, data={})
    assert r.status_code == 400 and "choose an image" in r.get_json()["error"]
    r = client.post(endpoint, data={"image": (io.BytesIO(b"hello"), "notes.txt")})
    assert r.status_code == 400 and "JPG and PNG" in r.get_json()["error"]
    r = client.post(endpoint, data={"image": (io.BytesIO(b"not really a jpeg"), "x.jpg")})
    assert r.status_code == 400 and "not a valid image" in r.get_json()["error"]
    r = client.post(endpoint, data={"image": (io.BytesIO(b"0" * (6 * 1024 * 1024)), "big.jpg")})
    assert r.status_code == 413


@has_model
def test_predict_returns_full_result():
    j = client.post("/predict", data={"image": (_jpg_bytes(), "sample.jpg")}).get_json()
    assert j["ok"] and j["class"] in webapp.CLASSES
    assert 0.0 <= j["confidence"] <= 1.0 and len(j["top3"]) == 3
    assert abs(sum(j["probabilities"].values()) - 1.0) < 1e-3
    assert j["top3"][0]["class"] == j["class"] and j["probabilities"][j["class"]] == j["confidence"]
    assert j["disclaimer"].startswith(DISCLAIMER)
    assert len(j["gradcam_png"]) > 100
    if j["class"] in ("mel", "bcc", "akiec"):
        assert j["recommendation"]["ingredients"] == []


@has_model
def test_predict_uses_profile():
    form = {"image": (_jpg_bytes(), "sample.jpg"), "skin_type": "burns_easily", "lesion_changed": "yes",
            "age_group": "not-a-valid-value"}
    rec = client.post("/predict", data=form).get_json()["recommendation"]
    assert rec["personalized"] and rec["referral_advised"]
    assert rec["profile_used"] == {"skin_type": "burns_easily", "lesion_changed": "yes"}


@has_model
def test_analysis_is_saved_shown_and_deleted():
    webapp.history.clear()
    j = client.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg"), "lesion_changed": "yes"}).get_json()
    assert j["ok"] and j["url"] == f"/analysis/{j['id']}"
    rid = j["id"]

    html = client.get(j["url"]).get_data(as_text=True)
    assert "Classification confidence" in html and "Professional assessment advised" in html
    guide = client.get(f"/analysis/{rid}/guidance").get_data(as_text=True)
    assert "Morning routine" in guide and "Evening routine" in guide
    assert client.get("/guidance", follow_redirects=True).status_code == 200
    for name in ["original.jpg", "input.png", "heatmap.png", "overlay.png", "thumb.jpg"]:
        assert client.get(f"/history/{rid}/{name}").status_code == 200
    assert rid in client.get("/history").get_data(as_text=True)
    assert "Total Analyses" in client.get("/").get_data(as_text=True)

    client.post(f"/history/{rid}/delete")
    assert webapp.history.get(rid) is None
    client.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg")})
    client.post("/history/clear")
    assert webapp.history.all() == []


def test_local_mode_sets_no_visitor_cookie():
    assert "Set-Cookie" not in client.get("/").headers


def test_public_demo_keeps_history_per_visitor(monkeypatch):
    monkeypatch.setattr(webapp, "PUBLIC_DEMO", True)
    webapp.history.clear()
    a, b = webapp.app.test_client(), webapp.app.test_client()
    a.set_cookie("visitor", "a" * 32)
    b.set_cookie("visitor", "b" * 32)
    rid = a.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg")}).get_json()["id"]

    assert rid in a.get("/history").get_data(as_text=True)
    assert rid not in b.get("/history").get_data(as_text=True)
    assert b.get(f"/analysis/{rid}").status_code == 200  # the result link itself still works
    assert b.post(f"/history/{rid}/delete").status_code == 404
    b.post("/history/clear")
    assert webapp.history.get(rid) is not None
    a.post("/history/clear")
    assert webapp.history.get(rid) is None

    cookie = webapp.app.test_client().get("/").headers.get("Set-Cookie", "")
    assert cookie.startswith("visitor=")
    assert "Secure" in cookie and "SameSite=None" in cookie and "Partitioned" in cookie


@has_model
def test_saved_record_matches_stateless_prediction():
    j = client.post("/predict", data={"image": (_jpg_bytes(), "s.jpg")}).get_json()
    rid = client.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg")}).get_json()["id"]
    rec = webapp.history.get(rid)
    assert rec["class"] == j["class"] and abs(rec["confidence"] - j["confidence"]) < 1e-6


def _encode(img, fmt, **kw):
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    buf.seek(0)
    return buf


@has_model
@pytest.mark.parametrize("name, mode, fmt", [("gray.png", "L", "PNG"), ("rgba.png", "RGBA", "PNG"),
                                             ("cmyk.jpg", "CMYK", "JPEG"), ("UPPER.JPG", "RGB", "JPEG")])
def test_common_image_variants_are_accepted(name, mode, fmt):
    img = Image.fromarray((np.random.RandomState(1).rand(120, 160, 3) * 255).astype("uint8")).convert(mode)
    j = client.post("/predict", data={"image": (_encode(img, fmt), name)}).get_json()
    assert j["ok"] and j["class"] in webapp.CLASSES


def test_decompression_bomb_is_rejected():
    big = Image.new("RGB", (8000, 6000), (200, 150, 120))  # 48 MP, small file
    for endpoint in ("/predict", "/api/analyze"):
        r = client.post(endpoint, data={"image": (_encode(big, "PNG"), "big.png")})
        assert r.status_code == 400 and "too large" in r.get_json()["error"]


@has_model
def test_damaged_record_does_not_break_pages():
    webapp.history.clear()
    rid = client.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg")}).get_json()["id"]
    good = client.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg")}).get_json()["id"]
    with open(os.path.join(webapp.history.root, rid, "record.json"), "w") as fh:
        fh.write("{broken")
    for url in ("/", "/history", "/guidance"):
        assert client.get(url, follow_redirects=True).status_code == 200
    assert client.get(f"/analysis/{rid}").status_code == 404
    assert [r["id"] for r in webapp.history.all()] == [good]
    webapp.history.clear()


@has_model
def test_unknown_profile_value_in_old_record_is_shown_raw():
    import json
    webapp.history.clear()
    rid = client.post("/api/analyze", data={"image": (_jpg_bytes(), "s.jpg"), "skin_type": "burns_easily"}).get_json()["id"]
    path = os.path.join(webapp.history.root, rid, "record.json")
    rec = json.load(open(path))
    rec["recommendation"]["profile_used"]["skin_type"] = "retired_option"
    json.dump(rec, open(path, "w"))
    assert "retired_option" in client.get(f"/analysis/{rid}").get_data(as_text=True)
    webapp.history.clear()


def test_failed_save_leaves_no_partial_record(monkeypatch):
    before = set(os.listdir(webapp.history.root))
    monkeypatch.setattr(webapp.history, "_write", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        webapp.history.save({}, b"", None, None)
    assert set(os.listdir(webapp.history.root)) == before
