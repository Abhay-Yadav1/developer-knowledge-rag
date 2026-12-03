FROM python:3.11-slim

# Environment variables: unbuffered logs aur bytecode files disable
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

WORKDIR /app

# `git` zaroori hai kyunki POST /ingest `git clone --depth 1` chalata hai
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Pehle dependencies install karo taaki Docker layer cache ka faayda mile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir fastapi uvicorn langgraph fastembed chromadb groq python-dotenv

# Application code copy karo
COPY src/ ./src/

# Security: Production container ko root user se nahi chalana chahiye
RUN useradd -m appuser && mkdir -p /app/chroma_db /app/.cache/fastembed && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]