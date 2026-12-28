"""Closed-loop agent replay with quantized, anonymous three-call timing windows."""

import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4


def schedule(workload, index, uniform):
    data = json.loads(Path(__file__).with_name(workload + ".json").read_text())
    if uniform:
        return [], [(i * 8, [(24, 0), (24, 12), (24, 8)]) for i in range(10)], 0
    # Rotate residents, arrival bursts and physical placement independently.
    profiles = data["arrivals"]
    order = data["arrivals_at"]
    arrivals = [
        (t, profiles[(j + 3 * index) % len(profiles)]) for j, t in enumerate(order)
    ]
    return data["resident"][2 * index : 2 * index + 2], arrivals, data["lead"]


async def episode(args, registry, identity, client, http, generate, workload):
    uniform = args.profile == "uniform"
    residents, arrivals, lead = schedule(workload, args.index, uniform)
    hot = args.index % 2
    tick = args.tick
    start = time.monotonic()
    turns = []
    owners = {}
    moves = Counter()
    targets = {}
    durations = {}
    active = set()
    ready = asyncio.Event()
    begin = asyncio.Event()
    tool_phase = asyncio.Event()
    waiting = set()

    # A pair of existing agents share a prefix owner. No new arrivals until
    # both GPUs are healthy. Use no test-specific signal in the Router API.
    async def agent(label, row, offset, resident):
        sid = uuid4().hex
        prompt = f"Task {label}. Compute {17 + len(label)} times 23. Use an arithmetic tool, check the result and justify it."
        for j, (budget, wait) in enumerate(row):
            targets[label, j] = budget
            if resident and j == 1 and not lead:
                # A common tool batch begins at the second completion, so a
                # small wall-clock difference cannot change the arrival phase.
                waiting.add(label)
                if len(waiting) == len(residents):
                    tool_phase.set()
                await tool_phase.wait()
            if j:
                await asyncio.sleep(wait * tick)
                prompt += f"\nTool result: {(17 + len(label)) * 23}. Check step {j}."
            elif not resident:
                await asyncio.sleep(max(0, origin + offset * tick - time.monotonic()))
            if not j:
                launched = start if resident else origin + offset * tick
            sent = False
            entered = time.monotonic()

            async def send(grant):
                nonlocal sent, prompt
                k = int(grant.backend_id)
                if (
                    sent
                    or k not in (0, 1)
                    or grant.weight_version != 0
                    or grant.backend_addr != args.backend[k]
                    or (resident and not j and k != hot)
                    or (label in owners and owners[label] != k and not args.estimated)
                ):
                    raise RuntimeError(
                        "Invalid replica, repeated generation or lost affinity"
                    )
                if owners.get(label, k) != k:
                    moves[label] += 1
                owners[label] = k
                sent = True
                dispatched = time.monotonic()
                if resident and not j:
                    active.add(label)
                    if len(active) == 2:
                        ready.set()
                    await begin.wait()
                meta = await generate(http, args.backend[k], prompt, budget)
                prompt += "\nAssistant: " + meta["excerpt"]
                turns.append(
                    dict(
                        agent=label,
                        turn=j,
                        backend=k,
                        lease=grant.lease_id,
                        tokens=meta["completion_tokens"],
                        entered=entered,
                        dispatched=dispatched,
                        finished=time.monotonic(),
                    )
                )
                return budget, "completed"

            if args.estimated:
                from areal.v2.inference_service.router.backend import Acquire

                prefill = max(1, len(prompt) // 4)
                request = Acquire(
                    **identity,
                    request_id=uuid4().hex,
                    session_id=sid,
                    work_ms=max(1, round(tick * 1000 * budget)),
                    prefill_ms={"0": prefill, "1": prefill},
                )

                async def issue(r, g):
                    if r.request_id != request.request_id:
                        raise RuntimeError("Lost turn identity")
                    value, outcome = await send(g)
                    hint = None
                    if j + 1 < len(row):
                        tokens, delay = row[j + 1]
                        hint = (
                            round(tick * 1000 * delay),
                            max(1, round(tick * 1000 * tokens)),
                        )
                    return value, outcome, hint

                (result,) = await client.execute_wave(http, [request], 1, issue)
            else:
                result = await client.execute(http, sid, send)
            if result != (budget, 0) or not sent:
                raise RuntimeError("Generation skipped or wrong result")
        await client.close_session(http, sid)
        durations[label] = time.monotonic() - launched

    origin = start
    async with asyncio.TaskGroup() as tasks:
        if residents:
            await registry.update_health(
                **identity, backend_id=str(1 - hot), healthy=False
            )
            for i, row in enumerate(residents):
                tasks.create_task(agent(f"resident-{i}", row, 0, True))
            async with asyncio.timeout(10):
                await ready.wait()
            await registry.update_health(
                **identity, backend_id=str(1 - hot), healthy=True
            )
            begin.set()
            if not lead:
                async with asyncio.timeout(30):
                    await tool_phase.wait()
            origin = time.monotonic() + lead * tick
        else:
            origin = time.monotonic()
        for i, (offset, row) in enumerate(arrivals):
            tasks.create_task(agent(f"new-{i}", row, offset, False))
    end = time.monotonic()
    snapshot = await registry.snapshot(**identity)
    actual = {(x["agent"], x["turn"]): x["tokens"] for x in turns}
    if (
        actual != targets
        or len(turns) != len(targets)
        or len({x["lease"] for x in turns}) != len(turns)
        or snapshot["outstanding"]
        or snapshot["state"] != "READY"
        or set(owners.values()) != {0, 1}
    ):
        raise RuntimeError("Work, replica usage or accounting mismatch")
    short = sorted(v for k, v in durations.items() if k.startswith("new-"))
    return dict(
        turns=turns,
        owners=owners,
        migrations=sum(moves.values()),
        durations=durations,
        started=start,
        finished=end,
        short_p95_s=short[-1],
        resident_s=max(
            (v for k, v in durations.items() if k.startswith("resident-")), default=0
        ),
        wall_s=end - start,
        tokens=sum(targets.values()),
        requests=len(turns),
        tokens_per_s=sum(targets.values()) / (end - start),
        tick=tick,
    )


def aggregate(results, samples):
    summary = {}
    for profile, policies in results.items():
        report = {}
        for policy, rows in policies.items():
            for row in rows:
                sm = [
                    s["sm_util_pct"]
                    for s in samples
                    if row["started"] <= s["start"] and s["end"] <= row["finished"]
                ]
                row["sm_windows"] = len(sm)
                if sm:
                    row["sm_pct"] = [
                        statistics.mean(col) for col in zip(*sm, strict=True)
                    ]
            report[policy] = [
                {
                    k: v
                    for k, v in item.items()
                    if k not in ("turns", "durations", "owners")
                }
                for item in rows
            ]
        pairs = []
        for a, b in zip(policies["least"], policies["candidate"], strict=True):
            if Counter(
                (x["agent"], x["turn"], x["tokens"]) for x in a["turns"]
            ) != Counter((x["agent"], x["turn"], x["tokens"]) for x in b["turns"]):
                raise RuntimeError("Mismatched generation budgets")
            pairs.append(
                {
                    k: b[k] / a[k]
                    for k in ("short_p95_s", "wall_s", "tokens_per_s", "resident_s")
                    if a[k] > 0
                }
            )
        report["ratios"] = pairs
        report["median"] = {k: statistics.median(p[k] for p in pairs) for k in pairs[0]}
        summary[profile] = report
    return summary
