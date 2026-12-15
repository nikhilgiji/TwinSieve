FROM python:3.12-slim

WORKDIR /app

# Install CPU PyTorch + TwinSieve API dependencies cleanly for lightweight cloud deployment
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY index.html research.html api.html ./
COPY web/ ./web/
COPY paper/ ./paper/
COPY demo/ ./demo/
COPY docs/research_spec.md docs/kaggle_quickstart.md ./docs/
COPY runs/kaggle_t4_v3/ ./runs/kaggle_t4_v3/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -e ".[api]"

EXPOSE 8000

CMD ["uvicorn", "adaptive_selector.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
