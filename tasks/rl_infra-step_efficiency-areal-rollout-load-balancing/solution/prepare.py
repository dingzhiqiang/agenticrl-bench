"""Export the participant workspace or the author reference from local AReaL Git."""

import argparse
import ast
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROUTER = "areal/v2/inference_service/router"
CLIENT = f"{ROUTER}/client.py"
BACKEND = f"{ROUTER}/backend.py"
SGLANG = "areal/engine/sglang_remote.py"
BASE = "e37eed3313f26c35b481865ac814374e05c17955"


def source(repo, revision, path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{revision}:{path}"], text=True
    )


def replace_once(root, path, original, replacement):
    file = root / path
    contents = file.read_text()
    if contents.count(original) != 1:
        raise ValueError(f"Expected a single edit location in {path}")
    file.write_text(contents.replace(original, replacement, 1))


def method(contents, class_name, method_name):
    cls = next(
        node
        for node in ast.parse(contents).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    node = next(node for node in cls.body if getattr(node, "name", None) == method_name)
    return "".join(
        contents.splitlines(keepends=True)[node.lineno - 1 : node.end_lineno]
    )


def materialize(repo, root):
    files = (
        f"{ROUTER}/app.py",
        f"{ROUTER}/backend.py",
        CLIENT,
        f"{ROUTER}/config.py",
        f"{ROUTER}/state.py",
        f"{ROUTER}/strategies.py",
        "areal/utils/logging.py",
        "areal/infra/workflow_executor.py",
        "areal/experimental/openai/proxy/proxy_rollout_server.py",
        SGLANG,
    )
    for path in files:
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source(repo, BASE, path))
    # The CPU subset uses namespace packages and the actual Router modules without
    # importing the full AReaL training and inference installations.


def use_starter_policy(root):
    code = (root / BACKEND).read_text()
    start = code.index("            bound = pool.sessions.get(request.session_id)")
    end = code.index("            response = LeaseResponse(", start)
    replace_once(
        root,
        BACKEND,
        code[start:end],
        """            candidates = [b for b in pool.backends.values() if b.healthy]
            if not candidates:
                raise RoutingError("UNAVAILABLE")
            backend = candidates[pool.round_robin_index % len(candidates)]
            pool.round_robin_index += 1
""",
    )
    replace_once(root, BACKEND, "import random\n", "import time\n")
    replace_once(
        root,
        BACKEND,
        "        self._lock = asyncio.Lock()\n",
        "        self._clock = time.monotonic\n        self._lock = asyncio.Lock()\n",
    )
    replace_once(
        root,
        BACKEND,
        "    last_command: SetPoolState | None = None\n",
        "    last_command: SetPoolState | None = None\n    round_robin_index: int = 0\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("areal_repo", type=Path)
    parser.add_argument("output", type=Path, help="A new directory for the task")
    parser.add_argument("--reference", action="store_true", help="Author's solved tree")
    args = parser.parse_args()
    repo, root = args.areal_repo.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    materialize(repo, root)
    replace_once(
        root,
        CLIENT,
        "class RouteClient:",
        'class GenerationConnectionError(GenerationRejectedError):\n    """No request reached the generation backend."""\n\n    code = "generation_connection_failed"\n\n\nclass RouteClient:',
    )
    use_starter_policy(root)
    for model, fields in (
        (
            "Acquire",
            "    work_ms: int | None = Field(default=None, ge=1, le=1_000_000, strict=True)\n",
        ),
        (
            "Release",
            "    return_after_ms: int | None = Field(default=None, ge=0, le=1_000_000, strict=True)\n"
            "    return_work_ms: int | None = Field(default=None, ge=1, le=1_000_000, strict=True)\n",
        ),
    ):
        header = f"class {model}(PoolIdentity):\n"
        replace_once(root, BACKEND, header, header + fields)
    replace_once(
        root,
        BACKEND,
        "    async def acquire(",
        "    async def acquire_wave(self, requests: list[Acquire]) -> list[LeaseResponse]:\n"
        '        """Place a simultaneous group of estimated turns. See lease-contract.md."""\n'
        "        raise NotImplementedError\n\n"
        "    async def acquire(",
    )
    shutil.copyfile(
        HERE / "environment" / ROUTER / "transport.py", root / ROUTER / "transport.py"
    )
    adapter = root / SGLANG
    classifier = method(adapter.read_text(), "SGLangBackend", "is_generation_rejection")
    adapter.write_text(
        "# SPDX-License-Identifier: Apache-2.0\n\n"
        '"""CPU portion of the SGLang generation adapter for the rollout task."""\n\n'
        "import json\n\n"
        "class SGLangBackend:\n"
        "    @staticmethod\n"
        f"{classifier}"
    )
    subprocess.run(
        ["git", "apply", str(HERE / "solution/wave-api.patch")], cwd=root, check=True
    )
    if args.reference:
        subprocess.run(
            ["git", "apply", str(HERE / "solution/routing.patch")], cwd=root, check=True
        )
    shutil.copyfile(HERE / "environment/requirements.txt", root / "requirements.txt")
    shutil.copyfile(HERE / "instruction.md", root / "instruction.md")
    for name in ("smoke.py", "cpu_support.py", "lease-contract.md"):
        shutil.copyfile(HERE / "environment" / name, root / name)


if __name__ == "__main__":
    main()
