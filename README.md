# Deep Learning Based Skin Disease Detection and Personalized Skincare Recommendation System

M.Tech thesis, IIT Patna. Student: Surya Prakash Mishra (Roll No. 25s08res74). Supervisor: Kushlam Chaurasia, Vice President, Jefferies Pune (June 2026 – Present)

A CNN classifies a dermoscopic image into one of the seven HAM10000 classes
(akiec, bcc, bkl, df, mel, nv, vasc), Grad-CAM shows which part of the image the model used,
and a rule-based module turns the prediction and an optional skin profile into general guidance.
The web app is called **SdermoAI**.

> Research prototype only. It is not a medical device and does not give a diagnosis.
> Please consult a qualified dermatologist for any skin concern.

## Results (test split, 1,527 images)

| Model | Accuracy | Balanced acc. | Macro F1 | Melanoma recall |
|---|---|---|---|---|
| EfficientNetB0 (tuned) | 0.708 | 0.657 | 0.597 | 0.667 |
| ResNet-50 (tuned, used in the app) | 0.737 | 0.648 | 0.609 | 0.780 |

The final run of each model was chosen on the validation split. All numbers come from the files in `results/`.

## Setup

Tested on macOS (Apple M3 Pro) with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

HAM10000 from Harvard Dataverse (doi:10.7910/DVN/DBW86T). The images are not in this repository.

```bash
mkdir -p data/raw data/metadata
curl -L -o part1.zip "https://dataverse.harvard.edu/api/access/datafile/3172585"
curl -L -o part2.zip "https://dataverse.harvard.edu/api/access/datafile/3172584"
unzip -j part1.zip "*.jpg" -d data/raw && unzip -j part2.zip "*.jpg" -d data/raw
curl -L -o data/metadata/HAM10000_metadata.csv "https://dataverse.harvard.edu/api/access/datafile/4338392?format=original"
```

The lesion-wise split (70/15/15 by `lesion_id`, seed 42) is already saved in `data/splits/`.
`python -m src.data` creates it again.

## Run

```bash
./run_all.sh        # split, train and evaluate EfficientNetB0 and ResNet-50, Grad-CAM
./run_tuned.sh      # second fine-tuning setting, validation-based selection
./run_analysis.sh   # bootstrap intervals, McNemar tests, screenshots, all tests
```

Single steps, for example:

```bash
python -m src.train --model resnet50 --variant tuned
python -m src.evaluate --model resnet50_tuned
pytest -q
```

Web app:

```bash
python app/app.py    # open http://127.0.0.1:5050
```

The trained model is too large for git. `python tools/fetch_model.py` downloads `resnet50_tuned.keras`
(weights only, 95 MB) from the [v1.0 release](https://github.com/mishrasurya/sdermoai-skin-lesion-guidance/releases/tag/v1.0)
into `models/`. It can also be trained with the scripts above.

Port 5050 is used because macOS AirPlay uses port 5000. All settings are in `config.yaml`.

The `Dockerfile` runs the app on a Linux server with CPU TensorFlow (`requirements-deploy.txt`).
There, `SKIN_PUBLIC_DEMO=1` gives every visitor an anonymous cookie, so each visitor sees only their own history.

## Tests

`pytest -q` runs 133 tests. The 3 tests in `tests/test_thesis_consistency.py` compare the thesis text with the
result files; they need the thesis sources, which are not published here, so they are skipped. Table 4.2 of the
thesis lists 131 tests; the 2 extra tests in `test_app.py` were added afterwards for the public demo mode
(each visitor sees only their own history).

## Project layout

```
src/              data split and pipeline, models, training, evaluation, statistics, Grad-CAM, recommendation
app/              Flask app (templates, CSS, JS), local history, model insights page
recommendation/   rules.json (advice per class and safety rules)
tests/            pytest tests (split leakage, pipeline, recommendation safety, app, browser)
tools/            model download, check that the app preprocessing matches the evaluation pipeline
data/splits/      train/val/test CSV files
results/          metrics, predictions, confusion matrices, curves, Grad-CAM, logs
```

## Limitations

- Trained and tested only on dermoscopic images from HAM10000 (one split). Phone photos and external data were not evaluated.
- Seven mostly pigmented lesion classes; acne, eczema and infections are not covered, and there is no "unknown" class.
- Very small test classes (10 df, 29 vasc images). Skin type is not recorded in HAM10000, so performance on darker skin was not measured.
- Confidence is not calibrated; below 0.60 the app only advises seeing a dermatologist.
- The advice text has not been reviewed by a dermatologist.

## License

The code is under the MIT License (see `LICENSE`). The HAM10000 data and the files derived from it
(`data/`, Grad-CAM images and app screenshots in `results/`) remain under the dataset's
CC BY-NC 4.0 license: Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common pigmented skin lesions. Sci Data 5, 180161 (2018).
