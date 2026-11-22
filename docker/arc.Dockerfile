# Image for both the ARC run and the search proxy (different commands). Not built in CI without a daemon.
FROM python:3.12-slim
WORKDIR /app
COPY vendor/AutoResearchClaw /app/arc
COPY navigator /app/navigator
COPY pyproject.toml /app/
COPY docker/search_proxy.py /app/search_proxy.py
# shortcut: installs ARC and navigator deps unpinned beyond pyproject; pin via a lock when the image is finalised.
RUN pip install --no-cache-dir /app/arc pydantic pyyaml httpx
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
