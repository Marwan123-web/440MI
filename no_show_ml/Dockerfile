# Containerized FastAPI + Gradio inference service
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and the trained model bundle
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

# Uvicorn entrypoint, mirroring the reference architecture (src.app.main -> src.api)
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
