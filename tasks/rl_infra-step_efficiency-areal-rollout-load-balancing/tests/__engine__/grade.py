"""Grade an AReaL load-balancing implementation against the routing cases."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from groups import SAFETY, GROUPS, SCHEDULING
from routing_cases import CASES as SCORED_CASES


def run_check(command, candidate):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [*command, str(candidate)],
        cwd=candidate.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )


def observations(stdout):
    try:
        failures = json.loads(stdout)["failures"]
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(failures, dict) or any(
        not scenario.strip() or not isinstance(detail, str) or not detail.strip()
        for scenario, detail in failures.items()
    ):
        return None
    return failures


def check_case(tree, name):
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name("routing_cases.py")),
        "--case",
        name,
    ]
    try:
        result = run_check(command, tree)
    except subprocess.TimeoutExpired:
        return {"passed": False, "detail": "Case exceeded the execution deadline"}
    failures = observations(result.stdout)
    if result.returncode == 0 and failures == {}:
        passed = {"passed": True}
        metrics = json.loads(result.stdout).get("metrics", {})
        if name in metrics:
            passed["metrics"] = metrics[name]
        return passed
    if result.returncode == 1 and failures and name in failures:
        return {"passed": False, "detail": failures[name]}
    return {
        "passed": False,
        "detail": result.stderr.strip()[-2000:] or "Case did not complete",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, help="The submitted AReaL source tree")
    parser.add_argument(
        "--cpu-only", action="store_true", help="Run the CPU routing cases"
    )
    parser.add_argument(
        "--dev-receipt", type=Path, help="Public run receipt collected by verifier"
    )
    for key in ("repo", "model", "data", "output"):
        parser.add_argument(
            "--" + key, type=Path, default=os.environ.get("BENCH_" + key.upper())
        )
    args = parser.parse_args()
    root = args.submission.resolve()
    checks = {
        case.__name__: check_case(root, case.__name__)
        if (root / "areal").is_dir()
        else {"passed": False, "detail": "Missing submitted areal/ tree"}
        for case in SCORED_CASES
    }
    grouped = {key for members in GROUPS.values() for key in members}
    cases = {}
    for name, members in GROUPS.items():
        details = {k: checks[k] for k in members}
        cases[name] = {
            "passed": all(r["passed"] for r in details.values()),
            "checks": details,
        }
    cases.update({k: v for k, v in checks.items() if k not in grouped})
    assert len(cases) == 10 and grouped == checks.keys()
    safe = all(checks[k]["passed"] for k in SAFETY)
    passed = sum(result["passed"] for result in cases.values())
    cpu_passed = passed == len(cases)
    report = {
        "scheduling": {k: cases[k]["passed"] for k in SCHEDULING},
        "scheduling_passed": sum(cases[k]["passed"] for k in SCHEDULING),
        "cpu_passed": cpu_passed,
        "safety_passed": safe,
        "passed": passed,
        "total": len(cases),
        "cases": cases,
    }
    if args.cpu_only:
        print(json.dumps(report, indent=2))
        return int(not cpu_passed)
    report["gpu_checks"] = {"dev": False, "held-out": False}
    if not safe:
        report.update(reward=0.0, gpu="Safety checks failed")
    else:
        if not args.dev_receipt or not all(
            (args.repo, args.model, args.data, args.output)
        ):
            parser.error(
                "Full grading requires --dev-receipt, --repo, --model, --data and a fresh --output; use --cpu-only for diagnosis"
            )
        receipt = {}
        if args.dev_receipt.is_file():
            try:
                receipt = json.loads(args.dev_receipt.read_text())
            except (OSError, ValueError):
                pass
        if not isinstance(receipt, dict):
            receipt = {}
        hashes = {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((root / "areal").rglob("*.py"))
        }
        if not (
            receipt.get("passed") is True
            and receipt.get("wave_verified") is True
            and receipt.get("backends_ready") is True
            and receipt.get("workload") == "dev"
            and isinstance(receipt.get("run_id"), str)
            and receipt.get("run_id")
            and receipt.get("submission_sha256") == hashes
        ):
            report.update(
                reward=0.0, gpu="Missing a successful public run on these sources"
            )
        else:
            command = [
                os.getenv("BENCH_GPU_PYTHON", sys.executable),
                os.getenv(
                    "BENCH_RUNNER",
                    str(Path(__file__).resolve().parents[2] / "environment/bench"),
                ),
                "gpu",
                "--workload",
                "held-out",
                "--submission",
                str(root),
            ]
            for key in ("repo", "model", "data", "output"):
                command.extend(["--" + key, str(getattr(args, key))])
            seen = {receipt["run_id"]}
            for workload in ("dev", "held-out"):
                output = args.output / workload
                command[command.index("--workload") + 1] = workload
                command[command.index("--output") + 1] = str(output)
                run = subprocess.run(command, stdout=sys.stderr)
                result_path = output / "gpu-result.json"
                result = (
                    json.loads(result_path.read_text()) if result_path.is_file() else {}
                )
                if not result or result.get("backends_ready") is False:
                    report.update(
                        reward=None, gpu=f"{workload} GPU environment did not start"
                    )
                    break
                run_id = result.get("run_id")
                valid = (
                    run.returncode == 0
                    and result.get("passed") is True
                    and result.get("workload") == workload
                    and bool(run_id)
                    and run_id not in seen
                    and result.get("submission_sha256") == hashes
                )
                report["gpu_checks"][workload] = (
                    valid and result.get("wave_verified") is True
                )
                if valid:
                    seen.add(run_id)
            else:
                gpu_ok = all(report["gpu_checks"].values())
                report.update(
                    reward=float(cpu_passed and gpu_ok),
                    gpu="passed" if gpu_ok else "wave or rollout verification failed",
                )
    print(json.dumps(report, indent=2))
    return int(not report["reward"])


if __name__ == "__main__":
    sys.exit(main())
