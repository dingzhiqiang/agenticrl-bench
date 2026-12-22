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
    "worker.export": (
        "producer.window_layout",
        "producer.bounded_pack",
        "producer.rollback",
        "producer.path_isolation",
        "producer.expiry",
        "producer.release_race",
        "producer.retirement",
    ),
    "actor.snapshot": (
        "consumer.reconstruction",
        "consumer.snapshots",
        "consumer.identity",
        "consumer.output_budget",
        "live.live_roundtrip",
    ),
    "actor.progress": (
        "consumer.arbitration",
        "consumer.executor_isolation",
    ),
    "actor.cancellation": ("consumer.fanout", "consumer.cancelled_read"),
    "actor.completion": (
        "consumer.retries",
        "consumer.uncertain_reads",
        "consumer.quarantine",
    ),
    "training.history": (
        "pressure.compact",
        "vision.containers",
        "vision.backing",
        "pressure.history",
    ),
    "training.delta": (
        "vision.crops",
        "pressure.sparse",
        "vision.delta",
        "pressure.many",
    ),
    "training.recovery": (
        "vision.eviction",
        "pressure.branches",
        "vision.mount",
        "vision.corruption",
        "pressure.rollback",
    ),
    "training.pipeline": ("vision.training", "pressure.trajectories"),
}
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
    # Give each measured four-rank workload the full four-CPU allocation.
    normal = [c for c in CASES if not c.startswith("pressure.")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        checks = dict(zip(normal, pool.map(evaluate, normal), strict=True))
    for c in CASES:
        if c not in checks:
            checks[c] = evaluate(c)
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
