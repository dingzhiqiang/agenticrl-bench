FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends util-linux libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -s /bin/bash agent
COPY __image__/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -m venv /opt/rewards \
    && /opt/rewards/bin/pip install --no-cache-dir harbor-rewardkit==0.2.3 litellm==1.103.0 \
    && ln -s /opt/rewards/bin/rewardkit /usr/local/bin/rewardkit \
    && rewardkit --help >/dev/null
COPY . /tests
RUN chmod -R go-w /tests && mkdir -p /app/submission
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /app/submission
