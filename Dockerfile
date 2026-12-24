FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

COPY requirements-ui.txt .
RUN python -m pip install -r requirements-ui.txt && python -m pip check

ENV GRADIO_ANALYTICS_ENABLED=False

COPY src ./src
COPY model ./model

EXPOSE 8000

CMD ["sh", "-c", "export API_URL=http://127.0.0.1:${PORT:-8000}; exec python -m uvicorn src.api.web:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
