"""Package only the selected AReaL runtime with the comparison routing policy."""

import argparse
import subprocess
import tarfile
import tempfile
from pathlib import Path

from pilot.prepare_pilot import ROUTER, round_robin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        tree = work / "tree"
        tree.mkdir()
        paths = [
            "areal",
            "examples/__init__.py",
            "examples/math/gsm8k_grpo_awex_colocate.yaml",
            "examples/multi_turn_math/config.py",
            "examples/multi_turn_math/gsm8k_rl_mt.py",
            "pyproject.toml",
            "LICENSE",
        ]
        archive = work / "base.tar"
        with archive.open("wb") as target:
            subprocess.run(
                ["git", "-C", str(args.repository), "archive", args.revision, *paths],
                stdout=target,
                check=True,
            )
        subprocess.run(["tar", "-xf", str(archive), "-C", str(tree)], check=True)
        round_robin(tree / ROUTER / "backend.py")
        # Keep platform detection, but omit device identification from logs
        # and the hardware-specific note in the vendored source.
        for relative, prefix in (
            ("areal/infra/platforms/__init__.py", 'logger.info(f"Detected '),
            (
                "areal/experimental/models/archon/qwen3/infra/parallelize.py",
                "# NOTE: We don't compile token dispatch and token combine",
            ),
        ):
            path = tree / relative
            lines = path.read_text().splitlines(keepends=True)
            path.write_text(
                "".join(line for line in lines if not line.lstrip().startswith(prefix))
            )
        with tarfile.open(args.output, "w:gz") as target:
            for path in paths:
                target.add(tree / path, arcname=path)


if __name__ == "__main__":
    main()
