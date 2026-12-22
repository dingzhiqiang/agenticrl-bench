"""Translate isolated verifier outcomes without importing submitted code."""

import json
import os
from pathlib import Path

from rewardkit import criterion


@criterion(shared=True, description="RTensor case {case} passes")
def check(workspace: Path, case: str) -> float:
    data = json.loads(Path(os.environ["RK_VERDICT"]).read_text())
    values = [item["passed"] for item in data["cases"].values()]
    if len(values) != 13 or any(type(v) is not bool for v in values):
        raise ValueError("Incomplete RTensor report")
    if sum(values) != data["passed"]:
        raise ValueError("Inconsistent RTensor report")
    return float(data["cases"][case]["passed"])
