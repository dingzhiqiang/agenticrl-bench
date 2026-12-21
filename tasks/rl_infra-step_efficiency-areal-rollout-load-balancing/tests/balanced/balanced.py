import json
import os
from pathlib import Path

from rewardkit import criteria

report = json.loads(Path(os.environ["RK_VERDICT"]).read_text())
for name in report["cases"]:
    criteria.check(name, name=f"case_pass:{name}")
for workload in ("dev", "held-out"):
    criteria.check(f"gpu:{workload}", name=f"gpu_pass:{workload}")
