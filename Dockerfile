FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data

RUN mkdir -p /data

COPY pyproject.toml requirements.txt README.md Makefile ./
COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests

EXPOSE 8000

CMD ["python3", "-m", "gas_grid_pressure.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
