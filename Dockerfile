# The dashboard, CPU only. Build:  docker build -t sat-change .
# Run:    docker run --rm -p 8501:8501 -v "$PWD/outputs:/app/outputs" sat-change
# Put the checkpoints you want to try in ./outputs. A head checkpoint downloads the public SSL4EO-S12 weights on first use.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch keeps the image small.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Editable install: the code finds data/ and outputs/ next to src/, so the sources stay in /app.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN pip install -e ".[geo,dashboard]"

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["python", "-m", "sat_change", "dashboard", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
