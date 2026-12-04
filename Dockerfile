FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_DEBUG=False \
    DATABASE_PATH=/tmp/db.sqlite3

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python manage.py collectstatic --noinput

EXPOSE 8000

CMD ["sh", "-c", ": \"${DJANGO_SECRET_KEY:?Set DJANGO_SECRET_KEY in Hostless}\"; : \"${ALLOWED_HOSTS:?Set ALLOWED_HOSTS to your Hostless hostname}\"; python manage.py migrate --noinput && exec gunicorn rempah_web.wsgi:application --bind 0.0.0.0:${PORT:-8000}"]
