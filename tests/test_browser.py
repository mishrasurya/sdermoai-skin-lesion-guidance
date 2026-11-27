"""Real-browser test of the analysis wizard (remove, change, start over, analyze another image)."""
import os
import shutil
import sys
import tempfile
import threading

import pytest

os.environ.setdefault("SKIN_HISTORY_DIR", tempfile.mkdtemp(prefix="sdermoai_test_history_"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
import app as webapp  # noqa: E402

selenium = pytest.importorskip("selenium")
from selenium import webdriver  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.support.ui import Select, WebDriverWait  # noqa: E402

SOURCE = os.path.join(webapp.ROOT, "data", "raw", "ISIC_0032130.jpg")
# macOS blocks headless Chrome from reading files in ~/Documents when started from a script there,
# so uploads are staged in a temporary folder first.
STAGE = tempfile.mkdtemp(prefix="sdermoai_upload_")
IMAGE = shutil.copy(SOURCE, STAGE) if os.path.exists(SOURCE) else SOURCE
OTHER_SOURCE = os.path.join(webapp.ROOT, "data", "raw", "ISIC_0032586.jpg")
OTHER = shutil.copy(OTHER_SOURCE, STAGE) if os.path.exists(OTHER_SOURCE) else OTHER_SOURCE
pytestmark = [pytest.mark.skipif(shutil.which("google-chrome") is None and not os.path.exists(
    "/Applications/Google Chrome.app"), reason="Chrome not installed"),
    pytest.mark.skipif(webapp.MODEL is None or not os.path.exists(IMAGE), reason="model or test image missing")]


@pytest.fixture(scope="module")
def base_url():
    from werkzeug.serving import make_server
    server = make_server("127.0.0.1", 0, webapp.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    opts = webdriver.ChromeOptions()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1300,1000")
    d = webdriver.Chrome(options=opts)
    yield d
    d.quit()


def visible(d, element_id):
    return d.find_element(By.ID, element_id).is_displayed()


def test_wizard_reset_and_new_analysis(base_url, browser):
    d = browser
    d.get(base_url + "/analyze")
    assert not visible(d, "reset-btn") and not d.find_element(By.ID, "next-btn").is_enabled()

    d.find_element(By.ID, "image").send_keys(IMAGE)
    assert visible(d, "preview") and visible(d, "reset-btn")

    assert not d.find_elements(By.ID, "remove-btn")
    assert visible(d, "replace-btn")

    d.find_element(By.ID, "image").send_keys(OTHER)  # what "Choose another image" does
    assert d.find_element(By.ID, "file-name").text == "ISIC_0032586.jpg"
    d.find_element(By.ID, "image").send_keys(IMAGE)
    d.find_element(By.ID, "next-btn").click()
    assert d.find_element(By.ID, "selected-name").text == "ISIC_0032130.jpg"
    Select(d.find_element(By.ID, "skin_type")).select_by_value("burns_easily")

    d.find_element(By.ID, "change-btn").click()
    assert visible(d, "preview") and visible(d, "dropzone") is False

    d.find_element(By.ID, "reset-btn").click()
    assert visible(d, "dropzone") and not d.find_element(By.ID, "next-btn").is_enabled()
    assert d.execute_script("return document.getElementById('skin_type').value") == ""

    d.find_element(By.ID, "image").send_keys(IMAGE)
    d.find_element(By.ID, "next-btn").click()
    d.find_element(By.ID, "next-btn").click()
    WebDriverWait(d, 90).until(lambda x: "/analysis/" in x.current_url
                               or x.find_element(By.ID, "error-3").get_attribute("hidden") is None)
    assert "/analysis/" in d.current_url, d.find_element(By.ID, "error-3").text
    assert "Melanocytic nevus (nv)" in d.find_element(By.CLASS_NAME, "pred-class").text

    d.find_element(By.ID, "new-analysis").click()
    WebDriverWait(d, 10).until(lambda x: x.current_url.endswith("/analyze"))
    assert visible(d, "dropzone")
    webapp.history.clear()
