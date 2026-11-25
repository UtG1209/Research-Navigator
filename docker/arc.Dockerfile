# Image for both the ARC run and the search proxy (different commands). Not built in CI without a daemon.
FROM python:3.12-slim
WORKDIR /app
COPY vendor/AutoResearchClaw /app/arc
# Only what the container runs (final review I6): arc_entry (python -m navigator.systems.arc_entry) and the proxy's
# PastSearch with their imports. Never the guards' post-T data, the split, key papers, the judge or the loop.
COPY navigator/__init__.py navigator/types.py navigator/llm.py /app/navigator/
COPY navigator/config/__init__.py navigator/config/loader.py /app/navigator/config/
COPY navigator/loop/__init__.py navigator/loop/trace.py /app/navigator/loop/
COPY navigator/search /app/navigator/search
COPY navigator/systems/__init__.py navigator/systems/arc_entry.py /app/navigator/systems/
COPY pyproject.toml /app/
COPY docker/search_proxy.py /app/search_proxy.py
# shortcut: installs ARC and navigator deps unpinned beyond pyproject; pin via a lock when the image is finalised.
RUN pip install --no-cache-dir "hatchling==1.26.3" && pip install --no-cache-dir --no-build-isolation /app/arc pydantic pyyaml httpx
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
