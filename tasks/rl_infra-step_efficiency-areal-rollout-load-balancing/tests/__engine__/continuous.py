"""Discrete-event serving. A decision changes queueing and the next arrival."""

import heapq
import itertools
import math
import random
import statistics
from uuid import uuid4

from replay import expect, new_pool


# Six consecutive inference calls, quantized into (tokens, tool ticks).
TRACE = (
    [(16, 90), (16, 10), (16, 19), (16, 14), (16, 8), (18, 9)],
    [(16, 6), (16, 7), (18, 8), (17, 13), (45, 6), (16, 5)],
    [(16, 4), (16, 6), (16, 32), (16, 6), (38, 11), (16, 12)],
    [(16, 90), (26, 14), (27, 9), (48, 11), (22, 6), (27, 12)],
    [(33, 28), (22, 13), (24, 22), (16, 14), (16, 8), (16, 62)],
)


def traffic(profile, rng, epoch, slots):
    # label, start, sequence of (preceding tool time, service time).
    # The first cohort represents bound prefixes restored at step entry.
    residents = []
    arrivals = []
    for i in range(slots):
        if profile == "stream":
            row = [(0, rng.uniform(19, 24)), (0.6, 0.9), (0.5, 0.7)]
        elif profile == "fan_in":
            row = [(0, 1.2), (1.1, rng.uniform(15, 21)), (0.6, 0.75)]
        elif epoch % 2:
            row = [(0, 1.1), (0.85, rng.uniform(19, 23)), (0.65, 1.1)]
        else:
            row = [(0, rng.uniform(19, 25)), (0.45, 1.2), (1, 1)]
        residents.append((f"owner-{i}", 0, row))
    n = slots * rng.randint(4, 6)
    for i in range(n):
        if profile == "stream":
            start = 2 + i * 10 / n
        elif profile == "fan_in":
            start = 1.25 + (i // max(2, slots)) * 0.32
        else:
            start = (1.2 if epoch % 2 else 2) + (i / n) ** 2 * 10
        row = [
            (rng.uniform(0.15, 1.1), rng.uniform(0.35, 1.15))
            for _ in range(rng.randint(3, 5))
        ]
        if profile == "steps":
            rate = (36, 41, 32, 38)[epoch // 3]
            seq = rng.choice(TRACE)
            row = [(g / rate, n / rate) for n, g in seq[: rng.randint(3, 6)]]
        arrivals.append((f"job-{i}", start + rng.uniform(0, 0.08), row))
    return residents, arrivals


async def simulate(profile, seed, candidate):
    from areal.v2.inference_service.router.backend import (
        BackendRegistry,
        Acquire,
        Release,
        CloseSession,
        SetPoolState,
    )

    rng = random.Random(seed)
    now = 500.0
    slots = 1 + seed % 2
    if candidate:
        registry = BackendRegistry()
        registry._clock = lambda: now
        pool, identity = await new_pool((slots, slots), registry=registry)
    latencies = []
    makespan = 0
    resident_wall = 0
    calls = 0
    expected = 0
    # One continuous pool, many waves. At a boundary only drained work can
    # publish. All agents already in the pool retain their earlier decisions.
    for epoch in range(12):
        version = 7 + epoch // 3 if profile == "steps" else 7
        if candidate and profile == "steps" and epoch and epoch % 3 == 0:
            for state, ver, seq in [
                ("PAUSED", version - 1, epoch * 2),
                ("READY", version, epoch * 2 + 1),
            ]:
                await pool.set_state(
                    identity["pool_id"],
                    SetPoolState(
                        run_id=identity["run_id"],
                        state=state,
                        control_seq=seq,
                        weight_version=ver,
                    ),
                )
        hot = (epoch + seed) % 2
        residents, arrivals = traffic(profile, rng, epoch, slots)
        epoch_start = now
        counts = [0, 0]
        available = [[now] * slots for _ in counts]
        owner = {}
        agenda = []
        serial = itertools.count()

        def enqueue(at, finish, job, j, lease):
            heapq.heappush(
                agenda, (at, 0 if finish else 1, next(serial), job, j, lease)
            )

        for label, start, row in residents + arrivals:
            enqueue(now + start, False, (uuid4().hex, label, now + start, row), 0, None)
            expected += len(row)
        while agenda:
            now, kind, _, job, j, lease = heapq.heappop(agenda)
            sid, label, opened, row = job
            initial = j == 0 and label.startswith("owner")
            if kind == 0:
                k = owner[sid]
                counts[k] -= 1
                if candidate:
                    await pool.release(
                        Release(
                            **identity, lease_id=lease.lease_id, outcome="completed"
                        )
                    )
                if j + 1 < len(row):
                    enqueue(now + row[j + 1][0], False, job, j + 1, None)
                else:
                    if candidate:
                        await pool.close_session(
                            CloseSession(**identity, session_id=sid)
                        )
                    if label.startswith("owner"):
                        resident_wall += now - opened
                    else:
                        latencies.append(now - opened)
                continue
            outage = (
                profile == "steps"
                and j == 0
                and not initial
                and epoch % 4 == 1
                and now - epoch_start < 2.2
            )
            if candidate:
                if outage:
                    await pool.update_health(
                        **identity, backend_id=str(hot), healthy=False
                    )
                if initial:
                    await pool.update_health(
                        **identity, backend_id=str(1 - hot), healthy=False
                    )
                lease = await pool.acquire(
                    Acquire(**identity, session_id=sid, request_id=uuid4().hex)
                )
                if initial:
                    await pool.update_health(
                        **identity, backend_id=str(1 - hot), healthy=True
                    )
                if outage:
                    await pool.update_health(
                        **identity, backend_id=str(hot), healthy=True
                    )
                k = int(lease.backend_id)
                expect(not outage or k != hot, "Used unhealthy replica")
                expect(
                    k in (0, 1) and lease.weight_version == version,
                    "Unknown replica or wrong version",
                )
            else:
                k = owner.get(
                    sid,
                    hot
                    if initial
                    else 1 - hot
                    if outage
                    else counts.index(min(counts)),
                )
            expect(
                (not initial or k == hot) and owner.setdefault(sid, k) == k,
                "Moved a bound session",
            )
            counts[k] += 1
            calls += 1
            # A fixed number of non-preemptive FIFO service slots per replica.
            free = heapq.heappop(available[k])
            done = max(now, free) + row[j][1]
            heapq.heappush(available[k], done)
            enqueue(done, True, job, j, lease)
        expect(counts == [0, 0] and calls == expected, "Lost or duplicated work")
        if candidate:
            expect(
                (await pool.snapshot(**identity))["outstanding"] == 0,
                "Leases did not drain",
            )
        makespan += now - epoch_start
        now += rng.uniform(0.4, 2)
    return (
        sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        makespan,
        resident_wall,
        calls,
    )


def sequence(name, profile):
    async def evaluate(_):
        rows = []
        for seed in (403, 1808, 3519, 5702, 6811, 7924):
            base = await simulate(profile, seed, False)
            actual = await simulate(profile, seed, True)
            expect(actual[3] == base[3], "Service budgets changed")
            rows.append(
                [round(a / b, 5) for a, b in zip(actual[:3], base[:3], strict=True)]
            )
        expect(
            statistics.median(p for p, _, _ in rows) <= 0.90
            and all(max(p, t, r) <= 1.10 for p, t, r in rows),
            f"P95, drain and resident ratios vs least outstanding: {rows}",
        )
        return rows

    evaluate.__name__ = name
    return evaluate


CONTINUOUS = (
    sequence("continuous_arrivals", "stream"),
    sequence("synchronized_returns", "fan_in"),
    sequence("training_steps", "steps"),
)
