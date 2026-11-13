FROM python:3.11-slim

# System deps: git (yfinance), curl (openmeteo requests), build tools (numpy/scipy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first — leverage Docker layer cache
COPY requirements.txt .

# Install PyTorch CPU-only (~800MB) instead of CUDA variant (~6GB).
# This pipeline does not use GPU — CPU-only is sufficient.
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies (skip torch line already installed above)
RUN grep -v "^torch" requirements.txt \
    | pip install --no-cache-dir -r /dev/stdin

# Copy source code and config (paths: dataset/src/paths.py)
# dataset/data, hoc-may-thong-ke/data and hoc-may-thong-ke/models are NOT copied — mounted as volumes at runtime
COPY dataset/src/ ./dataset/src/
COPY dataset/config/ ./dataset/config/
COPY dataset/run_pipeline.py ./dataset/run_pipeline.py
COPY hoc-may-thong-ke/src/ ./hoc-may-thong-ke/src/

ENV PYTHONUNBUFFERED=1

# Default command: generate pipeline report
# Override with docker compose run <service> to run specific stages
CMD ["python", "hoc-may-thong-ke/src/20_pipeline_report.py"]
