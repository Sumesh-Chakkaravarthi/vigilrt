FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIGILRT_REPLAY_MODE=1

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY data/ ./data/
COPY benchmarks/ ./benchmarks/

RUN pip install --no-cache-dir -e ".[proxy]" || pip install --no-cache-dir -e .

EXPOSE 8765 8766

CMD ["vigilrt-oscilloscope", "--replay", "--host", "0.0.0.0", "--port", "8765"]
