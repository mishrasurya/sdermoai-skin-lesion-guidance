# Public demo (Hugging Face Space, Docker SDK). Local use does not need Docker: python app/app.py
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY --chown=user . .
# trained ResNet-50 (weights only, 95 MB) from the GitHub release
ADD --chown=user https://github.com/mishrasurya/sdermoai-skin-lesion-guidance/releases/download/v1.0/resnet50_tuned.keras models/resnet50_tuned.keras

USER user
ENV SKIN_PUBLIC_DEMO=1 \
    SKIN_HISTORY_DIR=/tmp/sdermoai_history \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 7860
CMD ["gunicorn", "--chdir", "app", "-w", "1", "--threads", "4", "-t", "120", "-b", "0.0.0.0:7860", "app:app"]
