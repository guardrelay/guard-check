FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GUARD_CHECK_DATA_DIR=/data

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /usr/sbin/nologin guardcheck && mkdir -p /data && chown guardcheck:guardcheck /data

COPY pyproject.toml LICENSE TRADEMARKS.md THIRD_PARTY_NOTICES.md README.md ./
COPY guard_check ./guard_check

RUN pip install --no-cache-dir .

USER guardcheck
EXPOSE 8420
CMD ["uvicorn", "guard_check.server:app", "--host", "0.0.0.0", "--port", "8420"]
