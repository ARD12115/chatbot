# =============================================================================
# NIM Professional Chatbot — Docker Image
# Single-file Python CLI chatbot with SQLite memory, multi-backend LLM failover.
# =============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Non-root user + curl for healthcheck
RUN useradd --create-home --shell /bin/bash chatbot \
    && mkdir -p /app/data \
    && chown -R chatbot:chatbot /app \
    && apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# Copy source and install dependencies
COPY chatbot.py server.py requirements.txt .env.example ./
COPY static ./static/
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

USER chatbot

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
