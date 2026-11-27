#!/bin/zsh
# run_all.sh — full experiment: split -> test split -> EfficientNetB0 -> ResNet-50 -> compare -> Grad-CAM.
# Stops at the first error (set -e). Full output is saved in results/logs/.
set -e
set -o pipefail   # a failing python step stops the script even though output goes through tee
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p results/logs

echo "== 1. Data split ==";            python -m src.data                          2>&1 | tee results/logs/01_data.log
echo "== 2. Split test ==";            pytest -q tests/test_data_split.py          2>&1 | tee results/logs/02_split_test.log
echo "== 3. Train EfficientNetB0 =="; python -m src.train --model efficientnet    2>&1 | tee results/logs/03_train_efficientnet.log
echo "== 4. Evaluate EfficientNetB0 =="; python -m src.evaluate --model efficientnet 2>&1 | tee results/logs/04_eval_efficientnet.log
echo "== 5. Train ResNet-50 ==";       python -m src.train --model resnet50        2>&1 | tee results/logs/05_train_resnet50.log
echo "== 6. Evaluate ResNet-50 ==";    python -m src.evaluate --model resnet50     2>&1 | tee results/logs/06_eval_resnet50.log
echo "== 7. Compare ==";               python -m src.evaluate --compare            2>&1 | tee results/logs/07_compare.log
echo "== 8. Grad-CAM ==";              python -m src.gradcam --model efficientnet  2>&1 | tee results/logs/08_gradcam_efficientnet.log
                                       python -m src.gradcam --model resnet50      2>&1 | tee results/logs/09_gradcam_resnet50.log
echo "== ALL DONE =="
