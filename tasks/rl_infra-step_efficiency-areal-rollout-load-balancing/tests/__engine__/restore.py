"""Restore only the frozen source and public run receipt in a fresh directory."""

import hashlib
import sys
import tarfile
from pathlib import Path

bundle, target = map(Path, sys.argv[1:])
archive = bundle / "bundle.tar"
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
if digest != (bundle / "bundle.sha256").read_text().split()[0]:
    sys.exit("Submission archive checksum mismatch")
with tarfile.open(archive) as source:
    for member in source:
        path = Path(member.name)
        if not member.isfile() or ".." in path.parts:
            continue
        if path == Path("app/dev/gpu-result.json") or (
            path.is_relative_to("app/submission/areal") and path.suffix == ".py"
        ):
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.extractfile(member).read())
