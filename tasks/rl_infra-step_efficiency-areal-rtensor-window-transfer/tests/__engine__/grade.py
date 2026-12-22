"""Grade each incident in its own process group, with a hard timeout."""

import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


SCENARIOS = {
    "worker.packing": (
        "producer.window_layout",
        "producer.bounded_pack",
        "producer.rollback",
    ),
    "worker.leases": (
        "producer.path_isolation",
        "producer.expiry",
        "producer.release_race",
    ),
    "actor.batch": (
        "consumer.reconstruction",
        "consumer.snapshots",
        "consumer.identity",
        "consumer.output_budget",
    ),
    "actor.progress": (
        "consumer.retries",
        "consumer.uncertain_reads",
        "consumer.arbitration",
        "consumer.cancelled_read",
        "consumer.fanout",
    ),
    "rollout.live": ("live.live_roundtrip",),
}
for name in (
    "containers",
    "backing",
    "crops",
    "delta",
    "eviction",
    "mount",
    "corruption",
    "training",
):
    SCENARIOS["vision." + name] = ("vision." + name,)
CASES = tuple(case for checks in SCENARIOS.values() for case in checks)


def evaluate(case):
    runner = Path(__file__).resolve().with_name("run_case.py")
    submission = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as log:
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        proc = subprocess.Popen(
            [sys.executable, "-B", "-I", str(runner), str(submission), case],
            cwd=work,
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return dict(passed=False, reason="Watchdog timeout")
        log.seek(max(0, log.tell() - 4000))
        lines = log.read().decode(errors="replace").strip().splitlines()
        if proc.returncode == 0 and lines:
            try:
                report = json.loads(lines[-1])
                if report["case"] == case.split(".")[1]:
                    return dict(passed=True, metrics=report["metrics"])
            except (ValueError, TypeError, KeyError):
                pass
        return dict(passed=False, reason="\n".join(lines[-16:]) or "No verdict")


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        checks = dict(zip(CASES, pool.map(evaluate, CASES), strict=True))
    cases = {
        name: dict(
            passed=all(checks[c]["passed"] for c in names),
            checks={c: checks[c] for c in names},
        )
        for name, names in SCENARIOS.items()
    }
    print(
        json.dumps(
            {
                "cases": cases,
                "passed": sum(v["passed"] for v in cases.values()),
                "total": len(cases),
            },
            indent=2,
        )
    )
