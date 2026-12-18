FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PROMPTGUARD_PUBLIC=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY deploy/requirements.txt deploy/
RUN pip install --no-cache-dir -r deploy/requirements.txt
RUN useradd -m -u 1000 demo && mkdir -p models data && chown demo:demo models data
COPY deploy/assets.py deploy/assets.json deploy/smoke.py deploy/
COPY backend/ backend/
COPY ml/ ml/
COPY frontend/ frontend/
USER demo
ENV HOME=/home/demo
EXPOSE 7860
CMD ["sh","-c","python deploy/assets.py && unset HF_TOKEN && export HF_HUB_OFFLINE=1 && exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --no-access-log"]
