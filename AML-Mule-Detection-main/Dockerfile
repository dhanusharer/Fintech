FROM python:3.11-slim

WORKDIR /app

# Install system build and healthcheck dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Phase 3 runtime requirements
COPY requirements-phase3.txt .
RUN pip install --no-cache-dir -r requirements-phase3.txt

# Copy source code, migrations, and configurations
COPY alembic.ini .
COPY alembic/ ./alembic/
COPY src/ ./src/
COPY configs/ ./configs/
COPY pipelines/ ./pipelines/
COPY run_server.py .

EXPOSE 8000

ENV HOST=0.0.0.0
ENV PORT=8000
ENV ENVIRONMENT=production

CMD ["sh", "-c", "alembic upgrade head && python run_server.py"]
