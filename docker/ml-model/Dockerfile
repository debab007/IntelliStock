FROM python:3.11-slim

WORKDIR /app

# System deps for ta-lib, torch, tensorflow
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the app entrypoint — model weights, utils, and data are
# mounted as read-only volumes at runtime via docker-compose.yml
COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "30"]
