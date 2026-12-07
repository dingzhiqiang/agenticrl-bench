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
        paths = ["areal", "examples", "pyproject.toml", "LICENSE"]
        archive = work / "base.tar"
        with archive.open("wb") as target:
            subprocess.run(
                ["git", "-C", str(args.repository), "archive", args.revision, *paths],
                stdout=target,
                check=True,
            )
        subprocess.run(["tar", "-xf", str(archive), "-C", str(tree)], check=True)
        round_robin(tree / ROUTER / "backend.py")
        with tarfile.open(args.output, "w:gz") as target:
            for path in paths:
                target.add(tree / path, arcname=path)


if __name__ == "__main__":
    main()
