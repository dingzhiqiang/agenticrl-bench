"""Freeze matching AReaL runtimes for the two-GPU routing pilot."""

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROUTER = Path("areal/v2/inference_service/router")
ADAPTER = Path("areal/engine/sglang_remote.py")
ROUTING_FILES = (ROUTER / "app.py", ROUTER / "backend.py", ROUTER / "client.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method_span(path, class_name, method_name):
    root = ast.parse(path.read_text())
    cls = next(
        node
        for node in root.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node for node in cls.body if getattr(node, "name", None) == method_name
    )
    return method.lineno - 1, method.end_lineno


def adapt(path, body):
    start, end = method_span(path, "SGLangBackend", "is_generation_rejection")
    lines = path.read_text().splitlines(keepends=True)
    lines[start:end] = body.splitlines(keepends=True)
    path.write_text("".join(lines))
    ast.parse(path.read_text())


def round_robin(path):
    code = path.read_text()
    start = code.index("                minimum = min(")
    stop = code.index("            response = LeaseResponse(", start)
    code = (
        code[:start]
        + """                cursor = getattr(pool, "_pilot_rr_cursor", 0)
                backend = candidates[cursor % len(candidates)]
                pool._pilot_rr_cursor = cursor + 1
"""
        + code[stop:]
    )
    path.write_text(code)
    ast.parse(code)


def prepare(args):
    if args.receipt:
        submission = args.receipt.resolve().parent / "submission"
        recorded = json.loads(args.receipt.read_text())["submission_sha256"]
        if any(sha(submission / name) != value for name, value in recorded.items()):
            raise ValueError("Frozen submission hash mismatch")
    else:
        submission = args.submission.resolve()
    files = sorted(
        p.relative_to(submission) for p in (submission / "areal").rglob("*.py")
    )
    hashes = {str(name): sha(submission / name) for name in files}
    root = args.output.resolve()
    root.mkdir(exist_ok=False, parents=True)
    reference = root / "reference"
    reference.mkdir()
    if args.repo.is_file():
        # The image contains the immutable round-robin runtime archive only.
        subprocess.run(["tar", "-xf", str(args.repo), "-C", str(reference)], check=True)
    else:
        path = root / "runtime.tar"
        with path.open("wb") as archive:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(args.repo),
                    "archive",
                    args.commit,
                    "areal",
                    "examples",
                    "pyproject.toml",
                ],
                stdout=archive,
                check=True,
            )
        subprocess.run(["tar", "-xf", str(path), "-C", str(reference)], check=True)
        path.unlink()
        round_robin(reference / ROUTER / "backend.py")
    candidate = root / "candidate"
    shutil.copytree(reference, candidate)
    shutil.copyfile(
        submission / ADAPTER, candidate / "areal/engine/_pilot_submission_rejection.py"
    )
    adapt(
        candidate / ADAPTER,
        """    def is_generation_rejection(status: int, error_body: str) -> bool:
        from areal.engine._pilot_submission_rejection import SGLangBackend as SubmittedAdapter

        return SubmittedAdapter.is_generation_rejection(status, error_body)
""",
    )
    for name in files:
        if name != ADAPTER:
            (candidate / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(submission / name, candidate / name)
    # Keep the production request and parsing path. Delegate only the
    # context manager that opens the selected backend connection.
    remote = candidate / "areal/infra/remote_inf_engine.py"
    source = remote.read_text()
    anchor = "                    async with session.request(\n                        routed_request.method,"
    if source.count(anchor) != 1:
        raise ValueError("Pinned generation call changed")
    remote.write_text(
        source.replace(
            anchor,
            """                    from areal.v2.inference_service.router.transport import generation_response
                    async with generation_response(
                        session, routed_request.method,""",
        )
    )
    ast.parse(remote.read_text())
    # Both TP1 reader processes report only after AWEX completes its handshake.
    plugin = candidate / "areal/engine/awex/plugins/sglang_plugin.py"
    source = plugin.read_text()
    anchor = "        receiver.signal_finished_weights_update()\n        self._version = version\n"
    if source.count(anchor) != 1:
        raise ValueError("Pinned AWEX reader changed")
    plugin.write_text(
        source.replace(
            anchor,
            anchor
            + """
        import os
        from pathlib import Path
        if audit := os.environ.get("BENCH_TRAIN_DIR"):
            (Path(audit) / f"awex-{os.getpid()}-v{version}").touch()
""",
        )
    )
    for tree in (reference, candidate):
        replay_root = root / "replay-runtime" / tree.name
        replay_files = set(
            (
                *ROUTING_FILES,
                *(
                    ROUTER / (stem + ".py")
                    for stem in ("config", "state", "strategies")
                ),
                Path("areal/utils/logging.py"),
            )
        )
        if tree == candidate:
            replay_files.update(files)
        for name in replay_files:
            file = replay_root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tree / name, file)
        (replay_root / "areal/__init__.py").write_text(
            '"""AReaL Router subset for the real SGLang replay."""\n'
        )
    least = root / "replay-runtime" / "least"
    shutil.copytree(root / "replay-runtime" / "reference", least)
    backend = least / ROUTER / "backend.py"
    original = backend.read_text()
    start = original.index('                cursor = getattr(pool, "_pilot_rr_cursor"')
    end = original.index("            response = LeaseResponse(", start)
    backend.write_text(
        original[:start]
        + "                backend = min(candidates, key=lambda b: b.outstanding / b.spec.capacity)\n"
        + original[end:]
    )
    ast.parse(backend.read_text())
    assert sha(candidate / "areal/engine/_pilot_submission_rejection.py") == sha(
        submission / ADAPTER
    )
    (root / "provenance.json").write_text(
        json.dumps(
            {
                "base_commit": args.commit,
                "submission": str(submission),
                "submission_sha256": hashes,
                "candidate_runtime_modules": {
                    str(name): sha(candidate / name)
                    for name in (
                        *ROUTING_FILES,
                        ADAPTER,
                        Path("areal/engine/_pilot_submission_rejection.py"),
                    )
                },
                "reference_policy": "healthy round-robin with existing session affinity and lifecycle",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--receipt", type=Path)
    group.add_argument("--submission", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args())
