"""Grade an AReaL load-balancing implementation against the routing cases."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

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
        return {"passed": True}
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
        "--cpu-only", action="store_true", help="Run the nine CPU routing cases"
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
    if not (root / "areal").is_dir():
        parser.error("submission must contain the areal/ source directory")
    cases = {case.__name__: check_case(root, case.__name__) for case in SCORED_CASES}
    passed = sum(result["passed"] for result in cases.values())
    cpu_passed = passed == len(cases)
    report = {
        "cpu_passed": cpu_passed,
        "load_balancing_passed": cpu_passed,
        "passed": passed,
        "total": len(cases),
        "cases": cases,
    }
    if args.cpu_only:
        print(json.dumps(report, indent=2))
        return int(not cpu_passed)
    if not cpu_passed:
        report.update(reward=0.0, gpu="CPU checks failed")
    else:
        if not args.dev_receipt or not all(
            (args.repo, args.model, args.data, args.output)
        ):
            parser.error(
                "Full grading requires --dev-receipt, --repo, --model, --data and a fresh --output; use --cpu-only for diagnosis"
            )
        receipt = json.loads(args.dev_receipt.read_text())
        hashes = {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((root / "areal").rglob("*.py"))
        }
        if (
            receipt.get("backends_ready") is False
            and receipt.get("submission_sha256") == hashes
            and receipt.get("workload") == "dev"
        ):
            report.update(
                reward=None, gpu="Public SGLang warm-up failed before routing"
            )
        elif not (
            receipt.get("passed") is True
            and receipt.get("workload") == "dev"
            and receipt.get("run_id")
            and receipt.get("submission_sha256") == hashes
        ):
            report.update(
                reward=0.0, gpu="Missing a successful public run on these sources"
            )
        else:
            command = [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "bench"),
                "gpu",
                "--workload",
                "held-out",
                "--submission",
                str(root),
            ]
            for key in ("repo", "model", "data", "output"):
                command.extend(["--" + key, str(getattr(args, key))])
            run = subprocess.run(command, stdout=sys.stderr)
            result_path = args.output / "gpu-result.json"
            hidden = (
                json.loads(result_path.read_text()) if result_path.is_file() else {}
            )
            gpu_passed = (
                run.returncode == 0
                and hidden.get("passed") is True
                and hidden.get("workload") == "held-out"
                and bool(hidden.get("run_id"))
                and hidden["run_id"] != receipt["run_id"]
                and hidden.get("submission_sha256") == hashes
            )
            if not hidden or hidden.get("backends_ready") is False:
                report.update(reward=None, gpu="Held-out GPU environment did not start")
            else:
                report.update(
                    reward=float(gpu_passed), gpu="passed" if gpu_passed else "failed"
                )
    print(json.dumps(report, indent=2))
    return int(not report["reward"])


if __name__ == "__main__":
    sys.exit(main())
