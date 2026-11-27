#!/bin/zsh
# run_tuned.sh — second fine-tuning setting (100 layers unfrozen, lr 1e-4). Run after run_all.sh.
# Selection between baseline and tuned uses the validation split only.
set -e
set -o pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p results/logs

echo "== T1. Train EfficientNetB0 (tuned) =="; python -m src.train --model efficientnet --variant tuned 2>&1 | tee results/logs/10_train_efficientnet_tuned.log
echo "== T2. Evaluate on test ==";             python -m src.evaluate --model efficientnet_tuned       2>&1 | tee results/logs/11_eval_efficientnet_tuned.log
echo "== T3. Train ResNet-50 (tuned) ==";      python -m src.train --model resnet50 --variant tuned     2>&1 | tee results/logs/12_train_resnet50_tuned.log
echo "== T4. Evaluate on test ==";             python -m src.evaluate --model resnet50_tuned           2>&1 | tee results/logs/13_eval_resnet50_tuned.log
echo "== T5. Validation metrics (all runs) =="
for r in efficientnet efficientnet_tuned resnet50 resnet50_tuned; do
  python -m src.evaluate --model $r --val 2>&1 | tee -a results/logs/14_val_metrics.log
done
echo "== T6. Select final run per architecture (validation) =="; python -m src.evaluate --select  2>&1 | tee results/logs/15_select.log
echo "== T7. Comparison table (all runs) ==";                     python -m src.evaluate --compare 2>&1 | tee results/logs/16_compare_all.log
echo "== T8. Grad-CAM for the selected runs =="
for r in $(python -c "import json;print(' '.join(v['selected_run'] for v in json.load(open('results/final_selection.json')).values()))"); do
  python -m src.gradcam --model $r 2>&1 | tee -a results/logs/17_gradcam_selected.log
done
echo "== TUNED DONE =="
