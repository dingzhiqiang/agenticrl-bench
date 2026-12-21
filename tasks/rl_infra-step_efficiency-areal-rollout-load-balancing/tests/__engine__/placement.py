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


def first_tool_wait(i, rng, rank, capacity):
    for _ in range(capacity):
        session = uuid4().hex
        stop = -rng.uniform(7, 12) if rank == 0 else -rng.uniform(0.1, 0.8)
        yield Turn(i, session, stop - 4, stop)
        if rank:
            yield Turn(i, session, rng.uniform(0.5, 1.5), 6.5)
        # Recent activity is not necessarily an open tool wait.
        for _ in range(rng.randint(1, 4)):
            outcome = rng.choice(("failed", "aborted", "not_sent", "completed"))
            yield Turn(
                i,
                uuid4().hex,
                -2,
                -rng.uniform(0.01, 0.4),
                outcome,
                close=outcome == "completed",
            )


def tool_cadence(i, rng, rank, capacity):
    # A less recent completion can be closer to its next turn.
    for _ in range(capacity):
        gap = rng.uniform(7, 14)
        until = rng.uniform(5.6, 6.4) if rank == 0 else rng.uniform(0.6, 1.7)
        yield from recurring(
            i, rng, service=5, gap=gap, offset=gap - until, active=False
        )


def remaining_decode(i, rng, rank, capacity):
    for _ in range(capacity):
        service = rng.uniform(7.5, 16)
        left = rng.uniform(0.9, 1.9) if rank == 0 else rng.uniform(5.2, 7)
        yield from recurring(
            i, rng, service=service, gap=9, offset=service - left, active=True
        )


def replica_service(i, rng, rank, capacity):
    # A first turn lacks personal history. Peers on that replica provide evidence.
    typical = rng.uniform(2.4, 3.5) if rank == 0 else rng.uniform(8, 10)
    for n in range(7):
        end = -8 - 3 * n
        yield Turn(
            i,
            uuid4().hex,
            end - typical * (rng.uniform(0.8, 1.2) if n else 4),
            end,
            close=True,
        )
    for outcome in ("failed", "not_sent", "aborted"):
        yield Turn(i, uuid4().hex, -30, -rng.uniform(0.2, 2), outcome, close=True)
    for _ in range(capacity):
        age = rng.uniform(1.3, 1.9)
        yield Turn(i, uuid4().hex, -age, typical - age)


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


def concurrent_turns(i, rng, rank, capacity):
    # A short sibling finishing first is not a new idle period. A failed
    # sibling and duplicates do not change the original turn's start time.
    for _ in range(capacity):
        sid = uuid4().hex
        age = rng.uniform(2, 4)
        left = rng.uniform(0.5, 1.2) if rank == 0 else rng.uniform(5.5, 9)
        for turn in recurring(
            i,
            rng,
            service=age + left,
            gap=8,
            offset=age,
            active=True,
            session=sid,
            repeats=4,
        ):
            yield turn
            yield Turn(i, sid, turn.start + 0.1, turn.start + 0.35, retry=True)
            yield Turn(
                i, sid, turn.start + 0.2, turn.start + 0.6, "not_sent", retry=True
            )


def changed_epoch(i, rng, rank, capacity):
    # A new weight version changes response length. Sessions remain bound.
    for _ in range(capacity):
        sid = uuid4().hex
        for n in range(7):
            start = -310 + n * 20
            duration = rng.uniform(9, 11) if rank == 0 else rng.uniform(2, 3)
            yield Turn(i, sid, start, start + duration)
        age = rng.uniform(1.2, 2.1)
        left = rng.uniform(0.7, 1.2) if rank == 0 else rng.uniform(5.6, 9)
        yield from recurring(
            i,
            rng,
            service=age + left,
            gap=9,
            offset=age,
            active=True,
            session=sid,
            repeats=2,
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
    if profile is first_tool_wait:
        # First waits have no personal samples. Only old, already closed
        # trajectories have completed an entire tool round trip.
        gap = rng.uniform(7, 10) if rank == 0 else rng.uniform(1.8, 2.5)
        for n in range(6):
            sid = uuid4().hex
            end = -25 - n * 4
            yield Turn(i, sid, end - 6, end)
            yield Turn(i, sid, end + gap, end + gap + 6, close=True)
    if profile is replica_service:
        # Several recent short jobs obscure the slower service population.
        typical = rng.uniform(8.4, 9.0) if rank == 0 else rng.uniform(15, 24)
        durations = [typical] * 5 + [rng.uniform(1.1, 4) for _ in range(10)]
        rng.shuffle(durations)
        for n, duration in enumerate(durations):
            end = -12 - 2 * n
            yield Turn(i, uuid4().hex, end - duration, end, close=True)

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
        elif profile is first_tool_wait:
            idle = rng.uniform(0.2, 0.8)
            yield Turn(i, sid, -idle - 6, -idle)
            yield Turn(i, sid, gap - idle, gap - idle + 6)
        elif profile is tool_cadence:
            until = rng.uniform(6, 8) if rank == 0 else rng.uniform(0.5, 1.6)
            yield from waiting_mix(i, rng, sid, rng.uniform(3, 8), until, 6)
        elif profile is remaining_decode:
            left = rng.uniform(0.7, 1.8) if rank == 0 else rng.uniform(6, 12)
            yield from active_mix(i, rng, sid, rng.uniform(6, 14), left)
        elif profile is replica_service:
            age = rng.uniform(7, 7.6)
            yield Turn(i, sid, -age, typical - age)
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
        elif profile is concurrent_turns:
            left = rng.uniform(0.8, 1.7) if rank == 0 else rng.uniform(6, 12)
            age = rng.uniform(7, 14)
            yield from active_mix(i, rng, sid, age, left, overlap=True)
            yield Turn(i, sid, -age + 0.15, -age + 0.6, "not_sent", retry=True)
        elif profile in (changed_epoch, epoch_shift):
            # The old version has the opposite tool mix. The new version's
            # short decodes may recur several times inside one horizon.
            for n in range(8):
                end = -300 + 20 * n
                yield Turn(i, sid, end - (8 if rank == 0 else 1), end)
            duration = rng.uniform(1.1, 1.5)
            gap = rng.uniform(7, 8) if rank == 0 else rng.uniform(0.65, 0.95)
            until = rng.uniform(0.15, 0.5)
            yield from history(i, rng, sid, until - gap, [(gap, duration)] * 5)
            while until < HORIZON:
                yield Turn(i, sid, until, until + duration)
                until += duration + gap
        else:
            raise ValueError(profile)


def ordered_history(profile, i, rng, rank, capacity):
    """Replay order-sensitive traffic. Timing noise is independent of replica ID."""
    if profile is replica_service:
        # A burst of one-off jobs after a long quiet interval. Include some
        # jobs so short that the active generation has already outlived them.
        new = rng.uniform(8.2, 9.0) if rank == 0 else rng.uniform(15, 19)
        old = rng.uniform(15, 19) if rank == 0 else rng.uniform(8.2, 9.0)
        for end, duration, count in ((-rng.uniform(220, 350), old, 18), (-12, new, 6)):
            for k in range(count):
                service = duration if k % 3 else 2
                yield Turn(i, uuid4().hex, end - k - service, end - k, close=True)
        for _ in range(capacity):
            age = rng.uniform(7, 7.6)
            yield Turn(i, uuid4().hex, -age, new - age)
        return
    for _ in range(capacity):
        sid = uuid4().hex
        if profile is remaining_decode:
            # Same marginal distributions but a different association between
            # tool latency and the length of its response.
            age = rng.uniform(4, 9)
            short, long = age + rng.uniform(0.8, 1.6), age + rng.uniform(6, 11)
            fast, slow = rng.uniform(1, 2), rng.uniform(7, 10)
            gap = rng.choice([fast, slow])
            other = slow if gap == fast else fast
            service, alt = (short, long) if rank == 0 else (long, short)
            pairs = [(gap, service), (other, alt)] * 5
            yield from history(i, rng, sid, -age - gap, pairs)
            yield Turn(i, sid, -age, service - age)
        elif profile is concurrent_turns:
            # A small follower finishes just after its longer sibling.
            # Individual call times and the duration of a busy interval differ.
            age = rng.uniform(5, 9)
            end = -age - rng.uniform(7, 9)
            left = rng.uniform(1, 1.6) if rank == 0 else rng.uniform(6, 10)
            service = age + left
            for _ in range(5):
                start = end - service * rng.uniform(0.98, 1.02)
                yield Turn(i, sid, start, end - 0.2, retry=True)
                yield Turn(i, sid, end - 0.6, end)
                end = start - rng.uniform(7, 9)
            yield Turn(i, sid, -age, left - 0.2)
            yield Turn(i, sid, left - 0.6, left)
        else:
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
                end = start - pattern[(offset - n) % len(pattern)] * rng.uniform(
                    0.99, 1.01
                )
            end = -idle
            for n in range(len(pattern) + 1):
                start = end + pattern[(offset + n) % len(pattern)]
                if start >= HORIZON:
                    break
                end = start + duration
                yield Turn(i, sid, start, end)


ORDERED = (
    tool_cadence,
    remaining_decode,
    replica_service,
    mixed_burst,
    concurrent_turns,
)


def convoy(i, rng, rank, capacity):
    # The busiest-looking replica will empty first. All other owners
    # have open sessions with repeatable near-term tool completions.
    for _ in range(capacity):
        for _ in range(rng.randint(3, 5)):
            gap = rng.uniform(7, 10) if rank == 0 else rng.uniform(1.4, 2.8)
            yield from recurring(i, rng, service=6, gap=gap, offset=0.6, active=False)
        if rank == 0:
            yield from recurring(i, rng, service=6, gap=8, offset=5.1, active=True)


def inversion(i, rng, rank, capacity):
    for _ in range(capacity):
        for _ in range(2 if rank == 0 else 1):
            age = rng.uniform(3, 6)
            left = rng.uniform(0.4, 1.3) if rank == 0 else rng.uniform(6, 10)
            yield from recurring(
                i, rng, service=age + left, gap=8, offset=age, active=True, repeats=5
            )


def epoch_shift(i, rng, rank, capacity):
    # A release-only slowdown and its reversal at publication. No idle
    # gap gives away which population is current.
    for n in range(15):
        end = -128 - 5 * n
        duration = 16 if rank == 0 else 8.2
        yield Turn(i, uuid4().hex, end - duration, end, close=True)
    for n in range(5):
        duration = (8.1 if rank == 0 else 16) * rng.uniform(0.98, 1.02)
        end = -12 - 4 * n
        yield Turn(i, uuid4().hex, end - duration, end, close=True)
    for _ in range(capacity):
        for _ in range(2 if rank == 0 else 1):
            age = rng.uniform(7, 7.4)
            yield Turn(i, uuid4().hex, -age, (8.1 if rank == 0 else 16) - age)


UNEVEN = (convoy, inversion, epoch_shift)


async def wave(profile, rng, index, *, mode="basic"):
    from areal.v2.inference_service.router.backend import (
        Acquire,
        BackendRegistry,
        CloseSession,
        Release,
        SetPoolState,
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
    if profile in (changed_epoch, epoch_shift):
        events.append((-120, 1, -2))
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
        if j == -2:
            for seq, state, version in ((2, "PAUSED", 7), (3, "READY", 8)):
                await pool.set_state(
                    identity["pool_id"],
                    SetPoolState(
                        run_id=identity["run_id"],
                        control_seq=seq,
                        state=state,
                        weight_version=version,
                    ),
                )
            continue
        if j == -1:
            expect(
                profile in UNEVEN
                or len(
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
                    and (profile in UNEVEN or loads[k] == min(loads))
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


def placement_check(name, profiles):
    async def evaluate(_):
        metrics = {}
        missed = []
        for profile in profiles:
            regimes = [("basic", 71681)]
            if profile not in UNEVEN:
                regimes.append(("mixed", 85411))
            if profile in ORDERED:
                regimes.append(("ordered", 39149))
            for mode, seed in regimes:
                rng = random.Random(seed)
                rows = [await wave(profile, rng, j, mode=mode) for j in range(WAVES)]
                actual, uniform, best = map(sum, zip(*rows, strict=True))
                expect(uniform > best, "Replay has no placement opportunity")
                gain = (uniform - actual) / (uniform - best)
                scenario = f"{profile.__name__}/{mode}"
                metrics[scenario] = dict(
                    waves=WAVES,
                    selected=round(actual, 4),
                    uniform=round(uniform, 4),
                    hindsight=round(best, 4),
                    gain=round(gain, 4),
                )
                if gain < MIN_GAIN:
                    missed.append(f"{scenario} ({gain:.2%})")
        expect(not missed, f"Below {MIN_GAIN:.0%} on {missed}")
        return metrics

    evaluate.__name__ = name
    return evaluate


PLACEMENT_CASES = (
    placement_check("first_return", (first_tool_wait,)),
    placement_check("tool_phases", (tool_cadence,)),
    placement_check("parallel_turns", (concurrent_turns,)),
    placement_check("return_burst", (convoy, mixed_burst)),
    placement_check("decode_skew", (tail_interference, inversion)),
    placement_check("residual_service", (remaining_decode,)),
    placement_check("replica_drift", (replica_service,)),
    placement_check("new_policy_version", (changed_epoch, epoch_shift)),
)
