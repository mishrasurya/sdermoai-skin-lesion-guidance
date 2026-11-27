#!/bin/zsh
# Statistics, Grad-CAM, app screenshots and the full test run. Run after run_all.sh and run_tuned.sh.
set -e
set -o pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONPATH=.
mkdir -p results/logs

python -m src.analysis > results/logs/24_analysis.log
python -m src.stats > results/logs/25_stats.log
python tools/preprocessing_check.py > results/logs/23_preprocessing_check.log
for run in efficientnet_tuned resnet50_tuned; do python -m src.gradcam --model $run > results/logs/26_gradcam_$run.log; done

# screenshots: separate port and an empty history folder
export PORT=5057 SDERMOAI_URL=http://127.0.0.1:5057
rm -rf app_data/screenshot_history
mkdir -p results/screenshots && find results/screenshots -name '*.png' -delete
SKIN_HISTORY_DIR=app_data/screenshot_history python app/app.py > results/logs/18_app.log 2>&1 &
APP=$!
trap "kill $APP 2>/dev/null || true" EXIT
for i in $(seq 1 90); do curl -s $SDERMOAI_URL/ | grep -q "Welcome to SdermoAI" && break; sleep 2; done
kill -0 $APP 2>/dev/null || { echo "app did not start (see results/logs/18_app.log)"; exit 1; }
python tests/take_screenshots.py 2>&1 | tee results/logs/19_screenshots.log
kill $APP 2>/dev/null || true

pytest -q --cov=src --cov=app --cov-report=json:results/coverage.json --cov-report=html:results/coverage_html \
  --junitxml=results/test_report.xml 2>&1 | tail -3 | tee results/logs/20_pytest_all.log
