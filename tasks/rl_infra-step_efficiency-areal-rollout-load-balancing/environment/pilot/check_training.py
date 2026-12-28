"""Check a two-update pilot from the independent Router and trainer logs."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def grade(root, require_probe=True):
    needed = ("router-events.jsonl", "driver.log", "exit-code")
    missing = [name for name in needed if not (root / name).is_file()]
    if missing:
        return {"passed": False, "missing_artifacts": missing}
    events = [
        json.loads(line)
        for line in (root / "router-events.jsonl").read_text().splitlines()
        if line
    ]
    trainer = (root / "driver.log").read_text()
    backends = set()
    active = {}
    generation = []
    transitions = []
    old_lease_at_publish = []
    latest_version = 0
    paused_versions = set()

    for event in events:
        if event["status"] != 200:
            continue
        path = event["path"]
        req, resp = event["request"], event["response"]
        if path == "/routing/backends/register":
            backends.update(info["backend_id"] for info in req["backends"])
        if path == "/route" and req.get("target") == "backend":
            active[resp["lease_id"]] = (
                req.get("session_id"),
                resp["backend_id"],
                resp["weight_version"],
            )
        if path == "/routing/release":
            lease = active.pop(req["lease_id"], None)
            if lease is not None and req["outcome"] == "completed":
                generation.append(lease)
        if path.startswith("/routing/pools/") and path.endswith("/state"):
            seq, state, version = (
                req["control_seq"],
                req["state"],
                req["weight_version"],
            )
            transitions.append((seq, state, version))
            if state == "PAUSED":
                paused_versions.add(version)
            if version > latest_version:
                if state != "PAUSED" or latest_version not in paused_versions or active:
                    old_lease_at_publish.append(version)
                latest_version = version

    counts = Counter(backend for _, backend, _ in generation)
    versions = Counter(version for _, _, version in generation)
    by_session = defaultdict(list)
    for session, backend, version in generation:
        if session is not None:
            by_session[session].append((backend, version))
    multiturn = {
        key: entries for key, entries in by_session.items() if len(entries) >= 2
    }
    steps = re.findall(r"Train step (\d+)(?:/\d+)? done", trainer)
    published = {version for _, state, version in transitions if state == "READY"}
    checks = {
        "trainer_exited_cleanly": (root / "exit-code").read_text().strip() == "0",
        "two_registered_backends": len(backends) == 2,
        "both_backends_completed_generation": len(backends) == 2
        and set(counts) == backends,
        "multiturn_session_affinity": bool(multiturn)
        and all(
            len({backend for backend, _ in entries}) == 1
            for entries in multiturn.values()
        ),
        "old_epochs_drained_before_publication": latest_version > 0
        and not old_lease_at_publish,
        "both_updated_versions_published": latest_version == 2
        and {0, 1}.issubset(published)
        and 2 in paused_versions,
        "no_leases_outstanding_on_exit": not active,
        "generation_uses_newer_weights": {0, 1}.issubset(versions),
        "two_training_updates": len(set(steps)) >= 2,
    }
    if require_probe:
        checks["probe_session_recorded"] = (root / "probe-session").is_file()
    if (root / "probe-session").is_file():
        probe = (root / "probe-session").read_text().strip()
        acquisitions = [
            e["response"]
            for e in events
            if e["path"] == "/route"
            and e["status"] == 200
            and e["request"].get("session_id") == probe
        ]
        old = {e["lease_id"] for e in acquisitions if e["weight_version"] == 0}
        fresh = {e["lease_id"] for e in acquisitions if e["weight_version"] == 1}
        releases = [
            (e["request"]["lease_id"], e["request"]["outcome"])
            for e in events
            if e["status"] == 200
            and e["path"] == "/routing/release"
            and e["request"]["lease_id"] in old | fresh
        ]
        forwarded = root / "probe-generations.jsonl"
        sends = (
            [json.loads(line) for line in forwarded.read_text().splitlines()]
            if forwarded.exists()
            else []
        )
        result = root / "probe-result.json"
        result = json.loads(result.read_text()) if result.exists() else {}
        readers = [
            {p.name.split("-")[1] for p in root.glob(f"awex-*-v{version}")}
            for version in (1, 2)
        ]
        prefix_ok = (
            len(sends) == 2
            and sends[0]["version"] == 0
            and sends[0]["lease"] in old
            and len(old) == 2
            and bool(result.get("prefix_tokens"))
            and result.get("prefix_versions") == [0] * len(result["prefix_tokens"])
            and len(releases) == 3
            and releases[0] == (sends[0]["lease"], "completed")
            and sends[0]["backend"] == sends[1]["backend"]
        )
        if prefix_ok:
            old.remove(sends[0]["lease"])
            releases = releases[1:]
            sends = sends[1:]
        checks.update(
            prefix_and_continuation_same_owner=prefix_ok,
            old_reply_after_sender_pause=(root / "probe-held").exists()
            and (root / "sender-paused").exists(),
            old_lease_released_without_generation=len(old) == len(fresh) == 1
            and old.isdisjoint(fresh)
            and releases
            == [(next(iter(old)), "not_sent"), (next(iter(fresh)), "completed")],
            probe_generated_once_on_new_weights=len(sends) == 1
            and sends[0]["lease"] in fresh
            and sends[0]["version"] == 1
            and bool(result.get("tokens"))
            and result.get("versions") == [1] * len(result["tokens"]),
            both_awex_readers_applied_both_updates=len(readers[0]) == 2
            and readers[0] == readers[1],
        )
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "steps": steps,
        "ready_versions": sorted(published),
        "transitions": transitions,
        "old_lease_at_publish": old_lease_at_publish,
        "multiturn_sessions": len(multiturn),
        "completed_generations_by_backend": dict(counts),
        "completed_generations_by_version": dict(versions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_output", type=Path)
    parser.add_argument(
        "--legacy-fsdp", action="store_true", help="Read a historical FSDP2 pilot"
    )
    args = parser.parse_args()
    result = grade(args.train_output, require_probe=not args.legacy_fsdp)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result["passed"]))
