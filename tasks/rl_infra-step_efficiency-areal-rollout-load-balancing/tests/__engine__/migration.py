"""Check migrated owners and work against an independent event ledger."""

from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random
from uuid import uuid4

from placement import Scene
from replay import expect, routing_error


def objective(load, capacities, jobs, limit, chosen=None):
    """Enumerate legal destinations. Jobs specify (decode, cold costs, prior owner)."""
    best = None
    options = [list(costs) for _, costs, _ in jobs]
    assignments = product(*options) if chosen is None else [chosen]
    for dest in assignments:
        moved = sum(
            prev is not None and prev != k
            for (_, _, prev), k in zip(jobs, dest, strict=True)
        )
        if moved > limit:
            continue
        total = load.copy()
        cold = 0
        for k, (work, fees, _) in zip(dest, jobs, strict=True):
            if k not in fees:
                break
            cold += fees[k]
            total[k] += work + fees[k]
        else:
            value = (
                max(Fraction(total[k], rate) for k, rate in capacities.items()),
                cold,
                moved,
            )
            if best is None or value < best:
                best = value
    return best


class History(Scene):
    @classmethod
    async def create(cls, capacities=(1, 1)):
        s = await super().create(capacities)
        s.warm = set()
        s.pending = {}
        return s

    def call(self, sid, work, cold=None):
        if isinstance(cold, int):
            cold = dict.fromkeys(self.caps, cold)
        return self.turn(work, sid).model_copy(update={"prefill_ms": cold})

    async def state(self, status, increment=0):
        await super().state(status, increment)
        if increment:
            self.warm.clear()

    async def wave(self, *rs, limit=0):
        grants = await self.router.acquire_wave(
            [r.model_copy(deep=True) for r in rs], migration_budget=limit
        )
        expect(len(grants) == len(rs), "Incomplete batch")
        groups = {}
        for r, g in zip(rs, grants, strict=True):
            expect(
                g == await self.router.acquire(r.model_copy(deep=True)),
                "Wrong order or grant identity",
            )
            if r.request_id in self.active:
                expect(self.active[r.request_id][1] == g, "Acquired a second time")
                continue
            expect(
                g.backend_id in self.up
                and g.backend_addr == f"http://backend-{g.backend_id}.invalid"
                and g.weight_version == self.version
                and g.lease_id
                and g.lease_id not in self.issued,
                "Invalid reservation",
            )
            self.issued.add(g.lease_id)
            groups.setdefault(r.session_id, []).append((r, g))

        rates = {k: c for k, c in self.caps.items() if k in self.up}
        base = Counter()
        for r, g, start in self.active.values():
            base[g.backend_id] += max(1, min(5000, r.work_ms + start - self.ms))
        for sid, record in self.pending.items():
            base[self.sessions[sid]] += max(0, record["until"] - self.ms)
        for sid, (a, b) in self.forecasts.items():
            if sid not in groups:
                base[self.sessions[sid]] += max(
                    0, min(b, self.ms + 5000) - max(a, self.ms)
                )

        jobs = []
        chosen = []
        for sid, batch in groups.items():
            r, g = batch[0]
            expect(all(x.backend_id == g.backend_id for _, x in batch), "Sibling split")
            prev = self.sessions.get(sid)
            fixed = sid in self.pending or (prev is not None and r.prefill_ms is None)
            fees = {}
            for k in [prev] if fixed else rates:
                hit = k == prev and sid in self.warm
                fees[k] = 0 if hit or fixed or r.prefill_ms is None else r.prefill_ms[k]
            jobs.append((sum(min(a.work_ms, 5000) for a, _ in batch), fees, prev))
            chosen.append(g.backend_id)
        best = objective(base, rates, jobs, limit)
        got = objective(base, rates, jobs, limit, chosen)
        expect(
            got == best and best is not None,
            f"At {self.ms} ms observed {got}, optimum {best}",
        )
        for (sid, batch), key, (_, fees, prev) in zip(
            groups.items(), chosen, jobs, strict=True
        ):
            if sid not in self.pending:
                self.pending[sid] = dict(
                    previous=prev,
                    until=self.ms + fees[key],
                    forecast=self.forecasts.pop(sid, None),
                    outcomes=[],
                )
            self.sessions[sid] = key
            for r, g in batch:
                self.active[r.request_id] = (r, g, self.ms)
        await self.check()
        return grants

    async def finish(self, r, result="completed", hint=None):
        sid = r.session_id
        history = self.pending[sid]
        history["outcomes"].append(result)
        if result == "cancel":
            await self.router.cancel_acquire(r)
            del self.active[r.request_id]
            await self.check()
        else:
            await self.end(r, hint, result)
        if all(a.session_id != sid for a, _, _ in self.active.values()):
            self.pending.pop(sid)
            prev = history["previous"]
            outcomes = history["outcomes"]
            if "completed" in outcomes:
                self.warm.add(sid)
            elif "aborted" in outcomes:
                if prev != self.sessions[sid]:
                    self.warm.discard(sid)
            elif prev is not None:
                self.sessions[sid] = prev
                if history["forecast"]:
                    self.forecasts[sid] = history["forecast"]

    async def seed(self, key, count):
        ids = [uuid4().hex for _ in range(count)]
        for k in self.caps:
            await self.health(k, k == key)
        rs = [self.call(sid, 10) for sid in ids]
        await self.wave(*rs)
        for r in rs:
            await self.finish(r)
        for k in self.caps:
            await self.health(k, True)
        return ids

    async def flush(self):
        for r, _, _ in list(self.active.values()):
            await self.finish(r)


async def budgeted_moves(_):
    for cost, limit in [(4, 2), (20, 2), (0, 0), (0, 1)]:
        s = await History.create()
        a, b, anchor = await s.seed("0", 3)
        await s.wave(s.call(anchor, 10))
        await s.wave(s.call(a, 6, cost), s.call(b, 6, cost), limit=limit)
        await s.flush()
    # An unrelated hot owner fixes the peak. Minimize extra prefill before moves.
    s = await History.create((1, 2, 1))
    a, b = await s.seed("0", 2)
    (anchor,) = await s.seed("2", 1)
    await s.wave(s.call(anchor, 1100))
    await s.wave(
        s.call(a, 35, 0),
        s.call(b, 80, 130),
        s.call(uuid4().hex, 33, {"0": 20, "1": 2, "2": 80}),
        limit=2,
    )
    await s.flush()
    for rates in [(1, 2, 3), (3, 1, 2, 2)]:
        s = await History.create(rates)
        ids = await s.seed("0", 6)
        for i in range(4):
            jobs = [
                s.call(
                    sid,
                    50 + j * 71,
                    {k: (31 * j + 45 * int(k) + 6 * i) % 180 for k in s.caps},
                )
                for j, sid in enumerate(ids)
            ]
            await s.wave(*jobs, limit=i)
            await s.flush()


async def returning_agents(_):
    rng = Random(1451)
    s = await History.create((1, 3, 2))
    users = await s.seed("0", 8)
    for step in range(56):
        s.ms += rng.choice([13, 312, 633, 910, 1190])
        for r, _, _ in list(s.active.values()):
            if rng.random() < 0.67:
                await s.finish(
                    r, hint=(rng.choice([0, 800, 1500, 4900]), rng.randint(10, 5800))
                )
        selected = rng.sample(users, 5)
        calls = [
            s.call(sid, rng.randint(30, 5300), {k: rng.randrange(1500) for k in s.caps})
            for sid in selected
        ]
        if step % 4 == 0:
            calls.append(s.call(selected[0], 250, calls[0].prefill_ms))
        if s.active:
            calls.append(next(iter(s.active.values()))[0])
        await s.wave(*calls, limit=step % 4)
    await s.flush()


async def overlapping_moves(_):
    for last in ("completed", "not_sent", "aborted", "cancel"):
        s = await History.create()
        sid, hot = await s.seed("0", 2)
        first = s.call(sid, 6)
        await s.wave(first)
        await s.finish(first, hint=(850, 1900))
        busy = s.call(hot, 2700)
        await s.wave(busy)
        x, y = s.call(sid, 125, 1200), s.call(sid, 25, 1200)
        await s.wave(x, y, limit=1)
        await s.finish(x, "cancel")
        await s.router.cancel_acquire(x)
        s.ms += 239
        await s.finish(busy)
        z = s.call(sid, 47, 1600)
        await s.wave(z, y, s.call(uuid4().hex, 470), limit=1)
        await s.finish(y, "failed")
        await s.finish(z, last)
        await s.flush()
        await s.wave(s.call(uuid4().hex, 65), s.call(uuid4().hex, 500))
        await s.wave(s.call(sid, 110, 3000), limit=1)
        await s.flush()
        await s.wave(s.call(sid, 10))
        await s.flush()


async def cache_epoch(_):
    # An abort changes the owner without creating a cache hit there.
    # With a completion instead, the same next turn benefits from that hit.
    for outcome in ("aborted", "completed"):
        s = await History.create()
        sid, hot = await s.seed("0", 2)
        anchor = s.call(hot, 2050)
        await s.wave(anchor)
        r = s.call(sid, 100, 50)
        await s.wave(r, limit=1)
        await s.finish(r, outcome)
        await s.finish(anchor)
        await s.wave(s.call(sid, 80, {"0": 30, "1": 750}), limit=1)
        await s.flush()

    for resume in (False, True):
        s = await History.create()
        sid, hot = await s.seed("0", 2)
        await s.state("PAUSED")
        await s.state("READY", int(not resume))
        for outcome in ("aborted", "completed"):
            await s.wave(s.call(hot, 99))
            r = s.call(sid, 23, {"0": 840, "1": 180})
            await s.wave(r, limit=1)
            await s.finish(r, outcome)
            await s.flush()
        await s.state("PAUSED")
        await s.state("READY", 1)
        a = s.call(sid, 123, 1400)
        await s.wave(a)
        await s.wave(s.call(uuid4().hex, 333), s.call(uuid4().hex, 550))
        await s.finish(a, "cancel")
        await s.flush()
        await s.wave(s.call(sid, 28, {"0": 29, "1": 750}), limit=1)
        await s.flush()
        await s.health(s.sessions[sid], False)
        await routing_error(
            s.router.acquire_wave([s.call(sid, 42, 2)], migration_budget=1),
            "UNAVAILABLE",
        )
        await s.check()
