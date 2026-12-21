"""Score the verifier's report without importing participant code."""

import json
import os
from pathlib import Path

from rewardkit import criterion


def checks():
    report = json.loads(Path(os.environ["RK_VERDICT"]).read_text())
    cpu = {name: result["passed"] for name, result in report["cases"].items()}
    gpu = report["gpu_checks"]
    if len(cpu) != 16 or set(gpu) != {"dev", "held-out"}:
        raise ValueError("Incomplete routing verdict")
    results = {**cpu, **{f"gpu:{name}": ok for name, ok in gpu.items()}}
    if any(type(ok) is not bool for ok in results.values()):
        raise ValueError("Expected boolean routing checks")
    if report["reward"] != float(all(results.values())):
        raise ValueError("Inconsistent routing verdict")
    return results


@criterion(shared=True, description="Routing case {case} passes")
def check(workspace: Path, case: str) -> float:
    return float(checks()[case])


@criterion(shared=True, description="Fraction of CPU routing cases passed")
def cpu_fraction(workspace: Path) -> float:
    cpu = [ok for name, ok in checks().items() if not name.startswith("gpu:")]
    return sum(cpu) / len(cpu)
