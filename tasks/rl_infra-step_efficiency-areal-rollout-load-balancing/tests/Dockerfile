FROM ghcr.io/areal-project/areal-runtime:v2.1.1-sglang@sha256:3853c75ab45db847b0ab9602b247fd4f9fb40507efde2aeed9227a1c98a93715
USER root
WORKDIR /opt/routing
ENV BENCH_REPO=/opt/routing/runtime.tar.gz BENCH_MODEL=/models/Qwen3-0.6B BENCH_DATA=/data/gsm8k
COPY __image__/ ./
RUN /opt/.venv/bin/python assets.py && rm -rf /root/.cache/huggingface/hub && \
    uv venv --python /opt/.venv/bin/python /opt/routing/cpu && \
    uv pip install --python /opt/routing/cpu/bin/python -r requirements.txt && \
    useradd --create-home --shell /bin/bash agent && mkdir -p /app/submission
RUN UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install \
    --python 3.12 'harbor-rewardkit==0.2.3' --with 'litellm==1.103.0' && rewardkit --help > /dev/null
COPY . /tests
RUN rm -rf /tests/__image__ /tests/Dockerfile && chmod -R go-w /tests
ENV HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
WORKDIR /app/submission
