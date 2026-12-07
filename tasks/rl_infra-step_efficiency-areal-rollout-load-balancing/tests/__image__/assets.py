"""Install the pinned public model and training parquet while building the image."""

from pathlib import Path
from shutil import copyfile

from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir="/models/Qwen3-0.6B",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"],
)
dataset = Path("/data/gsm8k")
dataset.mkdir(parents=True, exist_ok=True)
name = "train-00000-of-00001.parquet"
source = hf_hub_download(
    "openai/gsm8k",
    "main/" + name,
    repo_type="dataset",
    revision="740312add88f781978c0658806c59bc2815b9866",
)
copyfile(source, dataset / name)
