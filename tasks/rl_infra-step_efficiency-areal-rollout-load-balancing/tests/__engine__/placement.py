"""Causal placement replays. Only the driver knows the future event schedule."""

import random
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from uuid import uuid4

from replay import expect, new_pool

HORIZON = 5.0
TAIL_AGE = 120.0
MIN_GAIN = 0.60
WAVES = 48


@dataclass(frozen=True)
class Turn:
    owner: int
    session: str
    start: float
    end: float
    outcome: str = "completed"
    close: bool = False
    retry: bool = False

    def overlap(self):
        seconds = max(0.0, min(HORIZON, self.end) - max(0, self.start))
        return seconds * (2 if self.start <= -TAIL_AGE else 1)


def recurring(owner, rng, *, service, gap, offset, active, repeats=3, session=None):
    """Place the last observed transition at -offset, then play its next turn."""
    sid = session or uuid4().hex
    start = -offset if active else gap - offset
    assert (start < 0 < start + service) if active else (start > 0)
    yield Turn(owner, sid, start, start + service)
    # A slow tool or an atypically long generation can interrupt a cadence.
    # Keep the most recent intervals predictive, without making them exact.
    for j in range(repeats):
        stall = (
            rng.uniform(2.2, 3.5)
            if j == 1 and repeats >= 3 and rng.random() < 0.4
            else 1
        )
        end = start - gap * rng.uniform(0.94, 1.06) * stall
        start = end - service * rng.uniform(0.94, 1.06) * stall
        yield Turn(owner, sid, start, end, retry=rng.random() < 0.35)


def tail_interference(i, rng, rank, capacity):
    # Equal occupancy, including a younger lease on the older replica.
    for _ in range(capacity):
        age = rng.uniform(4, 40) if rank == 0 else rng.uniform(126, 220)
        yield Turn(i, uuid4().hex, -age, rng.uniform(5, 9), retry=True)
        yield Turn(i, uuid4().hex, -rng.uniform(0.5, 3), 8)
        yield Turn(i, uuid4().hex, -250, -0.4, "aborted", close=True)


def tool_cadence(i, rng, rank, capacity):
    # A less recent completion can be closer to its next turn.
    for _ in range(capacity):
        gap = rng.uniform(7, 14)
        until = rng.uniform(5.6, 6.4) if rank == 0 else rng.uniform(0.6, 1.7)
        yield from recurring(
            i, rng, service=5, gap=gap, offset=gap - until, active=False
        )


def mixed_burst(i, rng, rank, capacity):
    # A warm decode plus an idle cohort. Both affect the cost of a burst.
    for _ in range(capacity):
        age = rng.uniform(1, 5)
        left = rng.uniform(0.8, 7)
        yield from recurring(i, rng, service=age + left, gap=8, offset=age, active=True)
        gap = rng.uniform(8, 14)
        until = rng.uniform(0.5, 6.8)
        yield from recurring(
            i, rng, service=rng.uniform(2, 6), gap=gap, offset=gap - until, active=False
        )


def history(i, rng, sid, end, samples, *, overlap=False):
    """Reconstruct prior successful cycles ending at a given time.

    Each (tool wait, decode) sample starts after the previous completion.
    Include at least one full short/long cycle in the observable prefix.
    """
    samples = list(samples)
    rng.shuffle(samples)
    for gap, duration in samples:
        start = end - duration * rng.uniform(0.98, 1.02)
        yield Turn(i, sid, start, end, retry=rng.random() < 0.3)
        if overlap:
            yield Turn(i, sid, start + 0.1, start + 0.5, retry=True)
        end = start - gap * rng.uniform(0.98, 1.02)
    yield Turn(i, sid, end - 3, end)


def active_mix(i, rng, sid, age, remaining, *, overlap=False):
    # Quick calls are common but cannot explain a turn that has already
    # outlived all of them. The long population is observed less frequently.
    samples = [(7, age * rng.uniform(0.2, 0.65)) for _ in range(6)]
    samples += [(7, age + remaining)] * 3
    yield from history(i, rng, sid, -age - 7, samples, overlap=overlap)
    yield Turn(i, sid, -age, remaining, retry=True)


def waiting_mix(i, rng, sid, elapsed, until, duration):
    # Short tool completions and longer calls predict different following
    # generations. The agent is still waiting when the wave arrives.
    samples = [(rng.uniform(0.7, 1.3), rng.uniform(2, 9)) for _ in range(6)]
    samples += [(elapsed + until, duration)] * 3
    yield from history(i, rng, sid, -elapsed, samples)
    yield Turn(i, sid, until, until + duration)


def mixed_history(profile, i, rng, rank, capacity):
    """A second traffic regime for each placement objective."""
    for _ in range(capacity):
        sid = uuid4().hex
        if profile is tail_interference:
            # A long decode can be nearly done. Estimate its residual
            # alongside a younger decode on the same replica.
            age = rng.uniform(130, 230)
            left = rng.uniform(0.8, 1.8) if rank == 0 else rng.uniform(8, 18)
            service = age + left
            # Long histories need finer jitter than a five-second horizon.
            for n in range(4):
                end = -age - 9 - n * (service + 9)
                yield Turn(i, sid, end - service * rng.uniform(0.998, 1.002), end)
            yield Turn(i, sid, -age, left)
            yield Turn(i, uuid4().hex, -rng.uniform(1, 4), 7)
        elif profile is tool_cadence:
            until = rng.uniform(6, 8) if rank == 0 else rng.uniform(0.5, 1.6)
            yield from waiting_mix(i, rng, sid, rng.uniform(3, 8), until, 6)
        elif profile is mixed_burst:
            yield from active_mix(i, rng, sid, rng.uniform(5, 12), rng.uniform(0.7, 7))
            yield from waiting_mix(
                i,
                rng,
                uuid4().hex,
                rng.uniform(3, 7),
                rng.uniform(0.6, 5.5),
                rng.uniform(1.2, 7),
            )
        else:
            raise ValueError(profile)


def ordered_history(profile, i, rng, rank, capacity):
    """Replay order-sensitive traffic. Timing noise is independent of replica ID."""
    for _ in range(capacity):
        sid = uuid4().hex
        # Multi-stage workflows revisit the same tools in order. The
        # multiset of past gaps alone does not reveal the next stage.
        idle = rng.uniform(0.2, 0.5)
        soon = rng.uniform(0.9, 1.5)
        late = rng.uniform(6.5, 9)
        if profile is tool_cadence:
            pattern = [late] + [soon] * rng.randint(1, 3)
            offset = 0 if rank == 0 else rng.randrange(1, len(pattern))
            duration = 6
        elif profile is mixed_burst:
            pattern = [soon, late, rng.uniform(2.5, 4.5)]
            offset = rng.randrange(len(pattern))
            duration = rng.uniform(1.4, 3.2)
        else:
            raise ValueError(profile)
        end = -idle
        for n in range(1, 4 * len(pattern) + 1):
            start = end - duration * rng.uniform(0.99, 1.01)
            yield Turn(i, sid, start, end)
            end = start - pattern[(offset - n) % len(pattern)] * rng.uniform(0.99, 1.01)
        end = -idle
        for n in range(len(pattern) + 1):
            start = end + pattern[(offset + n) % len(pattern)]
            if start >= HORIZON:
                break
            end = start + duration
            yield Turn(i, sid, start, end)


async def wave(profile, rng, index, *, mode="basic"):
    from areal.v2.inference_service.router.backend import (
        Acquire,
        BackendRegistry,
        CloseSession,
        Release,
    )

    width = 2 if profile is mixed_burst else 1
    size = 8 if width == 2 else (2, 3, 4, 8)[index % 4]
    capacities = [rng.choice((1, 2, 3)) for _ in range(size)]
    ranks = list(range(size))
    rng.shuffle(ranks)
    generate = {
        "basic": profile,
        "mixed": partial(mixed_history, profile),
        "ordered": partial(ordered_history, profile),
    }[mode]
    turns = [
        turn
        for i, rank in enumerate(ranks)
        for turn in generate(i, rng, rank, capacities[i])
    ]
    # The new wave remains live through the observation window. It never
    # counts as background work. Release events precede arrivals on ties.
    events = [(t.start, 2, j) for j, t in enumerate(turns)]
    events += [(t.end, 0, j) for j, t in enumerate(turns)]
    events += [
        (t.start + min(0.05, (t.end - t.start) / 2), 3, j)
        for j, t in enumerate(turns)
        if t.retry
    ]
    events.append((0, 1, -1))
    registry = BackendRegistry()
    now = rng.uniform(1000, 10000)
    origin = now
    registry._clock = lambda: now
    pool, identity = await new_pool(tuple(capacities), registry=registry)
    bindings, grants, probes = set(), {}, []
    counts = [0] * size
    version = 7

    async def release(lease, outcome):
        await pool.release(
            Release(**identity, lease_id=lease.lease_id, outcome=outcome)
        )

    for when, kind, j in sorted(events):
        now = origin + when
        if j == -1:
            expect(
                len(
                    set(Fraction(n, c) for n, c in zip(counts, capacities, strict=True))
                )
                == 1,
                "Replay did not start at a capacity tie",
            )
            for _ in range(width):
                req = Acquire(
                    **identity, request_id=uuid4().hex, session_id=uuid4().hex
                )
                lease = await pool.acquire(req)
                k = int(lease.backend_id)
                loads = [
                    Fraction(n, c) for n, c in zip(counts, capacities, strict=True)
                ]
                expect(
                    0 <= k < size
                    and loads[k] == min(loads)
                    and lease.weight_version == version,
                    "Wave violated capacity priority or used stale weights",
                )
                counts[k] += 1
                probes.append(lease)
            continue
        turn = turns[j]
        i = turn.owner
        if kind == 2:
            first = turn.session not in bindings
            if first:
                expect(when < 0, "Unexpected new background session after the wave")
                # Only control initial bindings. Every return and every scored
                # placement sees the full healthy set.
                for k in range(size):
                    if k != i:
                        await pool.update_health(
                            **identity, backend_id=str(k), healthy=False
                        )
            req = Acquire(**identity, request_id=uuid4().hex, session_id=turn.session)
            lease = await pool.acquire(req)
            expect(
                lease.backend_id == str(i) and lease.weight_version == version,
                "Background session moved or used stale weights",
            )
            if first:
                bindings.add(turn.session)
                for k in range(size):
                    if k != i:
                        await pool.update_health(
                            **identity, backend_id=str(k), healthy=True
                        )
            grants[j] = (req, lease)
            counts[i] += 1
        elif kind == 3:
            req, lease = grants[j]
            expect(
                await pool.acquire(req) == lease, "Retry did not recover the same lease"
            )
        else:
            _, lease = grants.pop(j)
            await release(lease, turn.outcome)
            if turn.retry:
                await release(lease, turn.outcome)
            counts[i] -= 1
            if turn.close:
                await pool.close_session(
                    CloseSession(**identity, session_id=turn.session)
                )
    state = await pool.snapshot(**identity)
    expect(
        state["outstanding"] == width
        and all(
            state["backends"][str(i)]["outstanding"] == count
            for i, count in enumerate(counts)
        ),
        "Background lease accounting diverged",
    )
    for lease in probes:
        await release(lease, "completed")
    expect(
        (await pool.snapshot(**identity))["outstanding"] == 0,
        "Probe wave did not drain",
    )
    costs = [
        sum(t.overlap() for t in turns if t.owner == i) / c
        for i, c in enumerate(capacities)
    ]
    return (
        sum(costs[int(p.backend_id)] for p in probes),
        width * sum(costs) / size,
        sum(sorted(costs)[:width]),
    )


def placement_case(profile):
    async def evaluate(_):
        metrics = {}
        missed = []
        regimes = [("basic", 71681), ("mixed", 85411)]
        if profile in (tool_cadence, mixed_burst):
            regimes.append(("ordered", 39149))
        for mode, seed in regimes:
            rng = random.Random(seed)
            rows = [await wave(profile, rng, j, mode=mode) for j in range(WAVES)]
            actual, uniform, best = map(sum, zip(*rows, strict=True))
            expect(uniform > best, "Replay has no placement opportunity")
            gain = (uniform - actual) / (uniform - best)
            metrics[mode] = dict(
                waves=WAVES,
                selected=round(actual, 4),
                uniform=round(uniform, 4),
                hindsight=round(best, 4),
                gain=round(gain, 4),
            )
            if gain < MIN_GAIN:
                missed.append(mode)
        expect(not missed, f"Below {MIN_GAIN:.0%} on {missed}: {metrics}")
        return metrics

    evaluate.__name__ = profile.__name__
    return evaluate


PLACEMENT_CASES = tuple(
    map(
        placement_case,
        (
            tail_interference,
            tool_cadence,
            mixed_burst,
        ),
    )
)
