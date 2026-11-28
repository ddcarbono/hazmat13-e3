# Contenedor del dashboard: mismo Python y mismas versiones que Render (render.yaml).
#   docker build -t hazmat13-e3 .
#   docker run --rm -p 8050:8050 hazmat13-e3                 # http://localhost:8050
#   docker run --rm hazmat13-e3 python -m pytest -q          # pruebas (las que necesitan fotografías se saltan)
FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8050
WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY . .
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8050
CMD ["sh", "-c", "gunicorn app:server --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:${PORT}"]
