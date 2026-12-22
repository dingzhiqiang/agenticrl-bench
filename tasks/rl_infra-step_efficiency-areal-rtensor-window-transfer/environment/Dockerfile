FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git procps libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -s /bin/bash agent
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /app/submission
COPY --chown=agent:agent areal/ areal/
COPY --chown=agent:agent smoke.py protocol.md LICENSE-AReaL ./
RUN chown agent:agent /app/submission && python smoke.py
