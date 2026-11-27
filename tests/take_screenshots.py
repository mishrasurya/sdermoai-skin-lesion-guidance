"""Screenshots of the running SdermoAI app with headless Chrome (Selenium), using real inference.

Start the app with a separate history folder first:
    SKIN_HISTORY_DIR=app_data/screenshot_history python app/app.py
then:
    PYTHONPATH=. python tests/take_screenshots.py
Writes results/screenshots/*.png and screenshots_log.txt.
"""
import os
import shutil
import tempfile
import time

import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select, WebDriverWait

from src.config import CFG
from src.data import image_path

URL = os.environ.get("SDERMOAI_URL", "http://127.0.0.1:5050")
OUT = os.path.join(CFG["paths"]["results_dir"], "screenshots")
RUN = os.path.splitext(os.path.basename(CFG["app"]["model_file"]))[0]
# Chrome may not read files in ~/Documents when started from a script there: stage uploads in a temp folder
STAGE = tempfile.mkdtemp(prefix="sdermoai_upload_")


def staged(path):
    return shutil.copy(path, STAGE)

PROFILE_A = {"skin_type": "burns_easily", "age_group": "18_40", "sensitive_skin": "yes",
             "sun_exposure": "high", "lesion_changed": "no"}
PROFILE_B = {"skin_type": "rarely_burns", "age_group": "over_60", "sensitive_skin": "no",
             "sun_exposure": "low", "lesion_changed": "yes"}


def chrome(width=1440):
    opts = webdriver.ChromeOptions()
    opts.add_argument("--headless=new")
    opts.add_argument(f"--window-size={width},1000")
    opts.add_argument("--hide-scrollbars")
    opts.add_argument("--force-device-scale-factor=1")
    return webdriver.Chrome(options=opts)


def shot(d, name, width=1440):
    h = d.execute_script("return document.documentElement.scrollHeight")
    d.set_window_size(width, max(900, h + 20))
    time.sleep(0.5)
    d.save_screenshot(os.path.join(OUT, name))
    d.set_window_size(width, 1000)


def analyse(d, path, profile, name_prefix):
    d.get(URL + "/analyze")
    d.find_element(By.ID, "image").send_keys(staged(path))
    if name_prefix == "02":
        shot(d, "02_analyze_upload.png")
    d.find_element(By.ID, "next-btn").click()
    for key, value in (profile or {}).items():
        Select(d.find_element(By.ID, key)).select_by_value(value)
    if name_prefix == "02":
        shot(d, "03_analyze_profile.png")
    d.find_element(By.ID, "next-btn").click()
    WebDriverWait(d, 90).until(lambda x: "/analysis/" in x.current_url
                               or x.find_element(By.ID, "error-3").get_attribute("hidden") is None)
    if "/analysis/" not in d.current_url:
        raise RuntimeError(d.find_element(By.ID, "error-3").text)
    time.sleep(0.6)
    name = d.find_element(By.CLASS_NAME, "pred-class").text
    conf = d.find_element(By.CLASS_NAME, "pred-conf").text
    return d.current_url, name, conf


def main():
    os.makedirs(OUT, exist_ok=True)
    pred = pd.read_csv(os.path.join(CFG["paths"]["results_dir"], RUN, "test_predictions.csv"))
    correct = pred[pred.label == pred.pred].sort_values("confidence", ascending=False)
    mel = correct[correct.dx == "mel"].iloc[0]
    nv = correct[correct.dx == "nv"].iloc[0]
    low = pred[pred.confidence < CFG["recommendation"]["min_confidence"]].sort_values("confidence")
    low = low.iloc[len(low) // 2]

    log = []
    d = chrome()
    try:
        d.get(URL + "/")
        shot(d, "01_dashboard_empty.png")

        url, name, conf = analyse(d, image_path(nv.image_id), PROFILE_A, "02")
        log.append(f"04_result_nv_profile_a.png: image={nv.image_id} true={nv.dx} profile=A -> {name} | {conf}")
        shot(d, "04_result_nv_profile_a.png")
        d.get(url + "/guidance")
        shot(d, "05_guidance_nv_profile_a.png")

        url, name, conf = analyse(d, image_path(nv.image_id), PROFILE_B, "x")
        log.append(f"06_guidance_nv_profile_b.png: image={nv.image_id} true={nv.dx} profile=B -> {name} | {conf}")
        d.get(url + "/guidance")
        shot(d, "06_guidance_nv_profile_b.png")

        url, name, conf = analyse(d, image_path(mel.image_id), PROFILE_A, "x")
        log.append(f"07_result_mel.png: image={mel.image_id} true={mel.dx} profile=A -> {name} | {conf}")
        shot(d, "07_result_mel.png")
        d.get(url + "/guidance")
        shot(d, "08_guidance_mel.png")

        url, name, conf = analyse(d, image_path(low.image_id), None, "x")
        log.append(f"09_result_low_confidence.png: image={low.image_id} true={low.dx} profile=none -> {name} | {conf}")
        shot(d, "09_result_low_confidence.png")

        bad = os.path.join(STAGE, "not_an_image.jpg")
        with open(bad, "w") as fh:
            fh.write("this is not an image")
        d.get(URL + "/analyze")
        d.find_element(By.ID, "image").send_keys(bad)
        d.find_element(By.ID, "next-btn").click()
        d.find_element(By.ID, "next-btn").click()
        WebDriverWait(d, 30).until(lambda x: x.find_element(By.ID, "error-3").get_attribute("hidden") is None)
        log.append(f"10_error_invalid_file.png: not_an_image.jpg -> {d.find_element(By.ID, 'error-3').text}")
        shot(d, "10_error_invalid_file.png")
        os.remove(bad)

        d.get(URL + "/history")
        shot(d, "11_history.png")
        d.get(URL + "/")
        shot(d, "12_dashboard.png")
        for tab, n in [("overview", 13), ("cm", 14), ("curves", 15), ("compare", 16), ("xai", 17), ("data", 18)]:
            d.get(f"{URL}/insights#{tab}")
            d.refresh()
            time.sleep(0.4)
            shot(d, f"{n}_insights_{tab}.png")
        d.get(URL + "/about")
        shot(d, "19_about.png")
    finally:
        d.quit()

    m = chrome(390)
    try:
        m.get(url.replace("/guidance", ""))
        shot(m, "20_mobile_result.png", 390)
        m.get(URL + "/")
        m.find_element(By.CLASS_NAME, "menu-btn").click()
        time.sleep(0.4)
        m.save_screenshot(os.path.join(OUT, "21_mobile_menu.png"))
    finally:
        m.quit()

    with open(os.path.join(OUT, "screenshots_log.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
