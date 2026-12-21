FROM ghcr.io/areal-project/areal-runtime:v2.1.1-sglang@sha256:3853c75ab45db847b0ab9602b247fd4f9fb40507efde2aeed9227a1c98a93715
USER root
WORKDIR /opt/routing
ENV BENCH_REPO=/opt/routing/runtime.tar.gz BENCH_MODEL=/models/Qwen3-0.6B BENCH_DATA=/data/gsm8k
COPY assets.py requirements.txt ./
RUN /opt/.venv/bin/python assets.py && rm -rf /root/.cache/huggingface/hub && \
    uv venv --python /opt/.venv/bin/python /opt/routing/cpu && \
    uv pip install --python /opt/routing/cpu/bin/python -r requirements.txt && \
    useradd --create-home --shell /bin/bash agent
COPY bench dev_2gpu.sh runtime.tar.gz LICENSE-AReaL ./
COPY pilot/ pilot/
COPY areal/ /app/submission/areal/
COPY smoke.py cpu_support.py lease-contract.md /app/submission/
RUN chown -R agent:agent /app/submission && install -d -o agent -g agent /app && \
    chmod -R a+rX /opt/routing /models/Qwen3-0.6B /data/gsm8k
ENV HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
WORKDIR /app/submission
