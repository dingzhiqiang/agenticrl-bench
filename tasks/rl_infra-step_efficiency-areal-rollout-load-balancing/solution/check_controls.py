"""Inject one routing fault at a time in disposable copies of the Golden tree."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROUTER = Path("areal/v2/inference_service/router")
CASES = Path(__file__).resolve().parents[1] / "tests/__engine__/routing_cases.py"

CONTROLS = [
    ("no_move", "budgeted_moves", "budget == 0", "True"),
    ("no_limit", "budgeted_moves", "moves > budget", "False"),
    ("cold_free", "budgeted_moves", "return request.prefill_ms[k]", "return 0"),
    ("no_hit", "cache_epoch", "sid in pool.warm and", "False and"),
    ("wrong_rate", "heterogeneous_rates", "unit // b.spec.capacity", "1"),
    ("no_decay", "elapsed_work", "ms + lease.started_ms - now", "ms"),
    ("no_pending", "returning_agents", "burst.prefill_end - now", "0"),
    ("no_forecast", "return_window", "key in work and sid not in returning", "False"),
    (
        "double_forecast",
        "returning_agents",
        "key in work and sid not in returning",
        "key in work",
    ),
    ("stale_cache", "cache_epoch", "pool.warm.clear()", "pass"),
    (
        "clear_pause",
        "cache_epoch",
        "pool.warm.clear()",
        "pool.warm.clear()\n            pool.warm.clear()",
    ),
    ("no_restore", "overlapping_moves", "if not burst.ran and", "if False and"),
    ("lose_hint", "overlapping_moves", "if burst.forecast is not None", "if False"),
    (
        "abort_rollback",
        "overlapping_moves",
        'outcome in ("completed", "aborted")',
        'outcome == "completed"',
    ),
    ("abort_hit", "cache_epoch", "elif burst.completed:", "elif burst.ran:"),
    ("one_probe", "drain_boundary", "stage in range(2)", "stage in range(1)"),
    ("bool_probe", "drain_boundary", "type(n) is int and n == 0", "n == 0"),
    ("no_recheck", "drain_boundary", "        await check()\n", "        pass\n"),
    ("stale_epoch", "lost_wave", "or self._control_seq != epoch", "or False"),
    ("ignore_cancel", "dispatch_races", "or execution.cancelled", "or False"),
    (
        "cancel_one",
        "lost_wave",
        'for row in body["requests"]',
        'for row in body["requests"][:1]',
    ),
    ("short_retry", "lost_wave", "attempts >= 3", "attempts >= 2"),
    (
        "move_active",
        "returning_agents",
        "sid in pool.bursts or r.prefill_ms",
        "False or r.prefill_ms",
    ),
    (
        "ignore_pending_health",
        "resume_health_sweep",
        "if pool.pending_health or not any",
        "if not any",
    ),
]


CONTROLS.extend(
    [
        (
            "infinite_memory",
            "prefix_pressure",
            'memory = window["memory"]',
            "memory = [100]*m",
        ),
        ("skip_migration_charge", "prefix_pressure", "agents[ids[i]][3][k]", "0"),
        (
            "ignore_rates",
            "prefix_pressure",
            'rates = window["rate"]',
            'rates = [1]*len(window["rate"])',
        ),
        ("future_leak", "tool_uncertainty", "tuple(seen),", "p,tuple(seen),"),
        ("equal_probability", "tool_uncertainty", "paths[p][0] * x", "1 * x"),
        (
            "one_future",
            "tool_uncertainty",
            'paths = window["paths"]',
            'paths = window["paths"][:1]',
        ),
        ("fixed_release", "tool_uncertainty", "pos + 1, t - nominal", "pos + 1, 0"),
        ("myopic", "tool_barrier", "end_step = len(paths[0][1])", "end_step = 1"),
        (
            "no_ordering",
            "group_tails",
            "permutations(jobs) for jobs",
            "[tuple(jobs)] for jobs",
        ),
        ("ignore_oldest", "consumption_age", "oldest[i] >= v - lag", "True"),
        ("consume_early", "consumption_age", 'if phase["consume"]:', "if True:"),
        ("inflate_recovery", "consumption_age", 'window["issued"],', "0,"),
        ("forget_pending", "consumption_age", ' - phase["pending"]', ""),
        (
            "double_scale",
            "consumption_age",
            "if starts <= slots",
            "if starts <= slots // m",
        ),
        ("orphan_counted", "consumption_age", "if ok and versions:", "if versions:"),
        ("unbounded_switch", "prefix_pressure", "len(moves) <= budget", "True"),
        ("resurrect_kv", "consumption_age", "if version != v:", "if False:"),
        ("credit_each_stage", "consumption_age", "issued + starts,", "issued,"),
        (
            "lost_affinity",
            "planned_delivery",
            "if planned is not None\n                    else place",
            "if False\n                    else place",
        ),
    ]
)


def check(solved, control):
    label, case, original, replacement = control
    with tempfile.TemporaryDirectory() as folder:
        tree = Path(folder)
        shutil.copytree(
            solved / "areal",
            tree / "areal",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        matches = [p for p in (tree / ROUTER).glob("*.py") if original in p.read_text()]
        if len(matches) != 1:
            raise ValueError(f"{label} no longer matches one source file")
        path = matches[0]
        path.write_text(path.read_text().replace(original, replacement, 1))
        result = subprocess.run(
            [sys.executable, "-B", str(CASES), "--case", case, folder],
            text=True,
            capture_output=True,
            timeout=45,
        )
        if result.returncode != 1:
            raise AssertionError(
                f"{label}: expected failure in {case}, got {result.returncode}"
            )
        if (
            label == "short_retry"
            and "RoutingError: ACQUIRE_CANCELLED" in result.stderr
        ):
            return "premature cancellation"
        return json.loads(result.stdout)["failures"][case]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    root = parser.parse_args().submission.resolve()
    for row in CONTROLS:
        print(row[0], row[1], check(root, row))
