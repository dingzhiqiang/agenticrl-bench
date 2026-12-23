"""Independent exact oracle and public-API ledger for simultaneous turns."""

from collections import Counter
from fractions import Fraction
from math import lcm
from uuid import uuid4

from replay import expect, new_pool, routing_error


def optimum(initial, capacities, costs):
    """Minimum peak for each subset assigned to the first k eligible replicas."""
    scale = lcm(*capacities.values())
    sums = [0]
    for work in costs:
        sums += [s + work for s in sums]
    dp = None
    for owner, capacity in capacities.items():
        price = [(initial[owner] + work) * (scale // capacity) for work in sums]
        if dp is None:
            dp = price
            continue
        nxt = []
        for mask in range(len(sums)):
            # Include the empty assignment even for a heavily preloaded owner.
            best = max(price[0], dp[mask])
            part = mask
            while part:
                best = min(best, max(price[part], dp[mask ^ part]))
                part = (part - 1) & mask
            nxt.append(best)
        dp = nxt
    return Fraction(dp[-1], scale)


class Scene:
    """Observe only grants and snapshots. Follow the solution's own ties."""

    @classmethod
    async def create(cls, capacities=(1, 1)):
        from areal.v2.inference_service.router import backend

        s = cls()
        s.api = backend
        s.router, s.identity = await new_pool(capacities)
        s.caps = {str(i): c for i, c in enumerate(capacities)}
        s.up = set(s.caps)
        s.ms = 100_000
        s.router._clock = lambda: (s.ms + 0.01) / 1000
        s.version, s.seq = 7, 1
        s.active, s.sessions, s.forecasts = {}, {}, {}
        s.issued = set()
        return s

    def turn(self, work, sid=None):
        return self.api.Acquire(
            **self.identity, request_id=uuid4().hex, work_ms=work, session_id=sid
        )

    async def health(self, key, up):
        await self.router.update_health(
            **self.identity, backend_id=key, healthy=up, control_seq=self.seq
        )
        (self.up.add if up else self.up.discard)(key)

    async def state(self, status, increment=0):
        self.seq += 1
        self.version += increment
        await self.router.set_state(
            self.identity["pool_id"],
            self.api.SetPoolState(
                run_id=self.identity["run_id"],
                state=status,
                control_seq=self.seq,
                weight_version=self.version,
            ),
        )
        if increment:
            self.forecasts.clear()
        await self.check()

    async def check(self):
        snap = await self.router.snapshot(**self.identity)
        counts = Counter(g.backend_id for _, g, _ in self.active.values())
        expect(
            snap["outstanding"] == len(self.active)
            and snap["sessions"] == len(self.sessions),
            "Reservation or session count mismatch",
        )
        for k in self.caps:
            expect(
                snap["backends"][k]["outstanding"] == counts[k],
                f"Wrong active count on {k}",
            )

    def accept(self, requests, grants):
        expect(
            isinstance(grants, list) and len(grants) == len(requests),
            "Expected one ordered grant per turn",
        )
        fresh = []
        for r, g in zip(requests, grants, strict=True):
            if r.request_id in self.active:
                expect(g == self.active[r.request_id][1], "Retry changed a live grant")
                continue
            k = g.backend_id
            expect(
                k in self.up
                and g.backend_addr == f"http://backend-{k}.invalid"
                and g.weight_version == self.version,
                "Invalid owner, address or policy",
            )
            expect(g.lease_id and g.lease_id not in self.issued, "Lease ID reused")
            self.issued.add(g.lease_id)
            self.forecasts.pop(r.session_id, None)
            fresh.append((r, g))
        if not fresh:
            return
        caps = {k: c for k, c in self.caps.items() if k in self.up}
        base = Counter()
        for a, g, t in self.active.values():
            base[g.backend_id] += (
                5000
                if a.work_ms is None
                else max(1, min(5000, t + a.work_ms - self.ms))
            )
        for sid, (start, end) in self.forecasts.items():
            # Cumulative service by each endpoint of the window.
            base[self.sessions[sid]] += max(0, min(end, self.ms + 5000) - start) - max(
                0, min(end, self.ms) - start
            )
        pinned = self.sessions.copy()
        costs = Counter()
        actual = base.copy()
        for r, g in fresh:
            sid, k = r.session_id, g.backend_id
            if sid is not None:
                expect(
                    self.sessions.setdefault(sid, k) == k,
                    "Split a session across owners",
                )
            if r.work_ms is None:
                if sid not in pinned:
                    counts = Counter(x.backend_id for _, x, _ in self.active.values())
                    loads = {i: Fraction(counts[i], c) for i, c in caps.items()}
                    expect(
                        loads[k] == min(loads.values()),
                        "Legacy admission ignored wave leases",
                    )
            else:
                charge = min(5000, r.work_ms)
                actual[k] += charge
                if sid in pinned:
                    base[pinned[sid]] += charge
                else:
                    costs[(sid, r.request_id if sid is None else None)] += charge
            self.active[r.request_id] = (r, g, self.ms)
        if fresh[0][0].work_ms is not None:
            target = optimum(base, caps, costs.values())
            observed = max(Fraction(actual[k], c) for k, c in caps.items())
            expect(
                target == observed, f"Peak {observed}, optimum {target} at {self.ms} ms"
            )

    async def wave(self, *rs, single=False):
        if single:
            grants = [await self.router.acquire(rs[0].model_copy())]
        else:
            grants = await self.router.acquire_wave([r.model_copy() for r in rs])
        self.accept(rs, grants)
        await self.check()
        for r, g in zip(rs, grants, strict=True):
            expect(
                await self.router.acquire(r.model_copy()) == g,
                "Wrong response order or duplicate lease",
            )
        await self.check()
        return grants

    async def end(self, r, forecast=None, outcome="completed"):
        _, g, _ = self.active.pop(r.request_id)
        delay, work = forecast or (None, None)
        msg = self.api.Release(
            **self.identity,
            lease_id=g.lease_id,
            outcome=outcome,
            return_after_ms=delay,
            return_work_ms=work,
        )
        await self.router.release(msg.model_copy())
        sid = r.session_id
        if (
            forecast
            and outcome == "completed"
            and sid in self.sessions
            and all(a.session_id != sid for a, _, _ in self.active.values())
        ):
            self.forecasts[sid] = (self.ms + delay, self.ms + delay + work)
        await self.check()
        return msg

    async def close(self, sid):
        await self.router.close_session(
            self.api.CloseSession(**self.identity, session_id=sid)
        )
        self.forecasts.pop(sid, None)
        self.sessions.pop(sid, None)
        await self.check()

    async def drain(self):
        for r, _, _ in list(self.active.values()):
            await self.end(r)

    async def reject(self, code, *rs):
        await routing_error(self.router.acquire_wave(list(rs)), code)
        await self.check()


async def joint_partition(_):
    for weights in (
        [8, 7, 6, 5, 4],
        [22, 18, 14, 11, 9, 6],
        [7400, 4350, 3050, 1870, 1010, 750, 40],
    ):
        s = await Scene.create()
        await s.wave(*(s.turn(w) for w in weights))
        await s.drain()


async def heterogeneous_rates(_):
    for caps in [(3, 2, 1), (2, 5, 4, 3), (10**17, 10**17 + 1)]:
        s = await Scene.create(caps)
        await s.wave(s.turn(1), single=True)
        await s.wave(*(s.turn(w) for w in [11, 97, 42, 19, 56, 12, 10, 8, 7, 81]))
        await s.wave(s.turn(None), single=True)
        await s.drain()


async def session_constraints(_):
    s = await Scene.create((2, 3, 4))
    a, b, c = (uuid4().hex for _ in range(3))
    await s.wave(s.turn(41, a), s.turn(22, b), s.turn(18, a), s.turn(55), s.turn(61))
    await s.drain()
    await s.wave(
        s.turn(260),
        s.turn(180, c),
        s.turn(122, b),
        s.turn(155, c),
        s.turn(197, a),
        s.turn(219),
    )
    await s.drain()


async def elapsed_work(_):
    s = await Scene.create((1, 2, 1))
    a = s.turn(6700)
    await s.wave(a, s.turn(20), s.turn(1150))
    for elapsed in [100, 1730, 4840, 30000]:
        s.ms += elapsed
        requests = [s.turn(w) for w in [150, 321, 722, 1700, 1200]]
        await s.wave(*requests, a)
        for r in requests:
            await s.end(r)
    await s.wave(s.turn(None), single=True)
    await s.wave(s.turn(401), s.turn(923), s.turn(175))
    await s.drain()


async def return_window(_):
    s = await Scene.create()
    sid = uuid4().hex
    r = s.turn(90, sid)
    await s.wave(r)
    await s.end(r, (4600, 1800))
    # A single estimated request must also see a pending tool return.
    await s.wave(s.turn(100), single=True)
    await s.drain()
    for dt in [0, 399, 1301, 3400]:
        s.ms += dt
        await s.wave(s.turn(630), s.turn(330), s.turn(500), s.turn(840))
        await s.drain()
    await s.wave(s.turn(50, sid), s.turn(400), s.turn(450))
    await s.drain()
    await s.wave(s.turn(50), s.turn(60), s.turn(110))
    await s.drain()

    # At the right edge of the horizon there is no overlap. One
    # millisecond later the skew breaks a tie on two identical replicas.
    r = s.turn(14, sid)
    await s.wave(r)
    await s.end(r, (5000, 2000))
    await s.wave(s.turn(25), s.turn(35))
    await s.drain()
    s.ms += 1
    await s.wave(s.turn(14), single=True)
    await s.drain()
    s.ms += 7000
    await s.wave(s.turn(55), s.turn(77))
    await s.drain()


async def sibling_release(_):
    s = await Scene.create()
    sid = uuid4().hex
    a, b = s.turn(40, sid), s.turn(10, sid)
    await s.wave(a, b)
    old = await s.end(a, (0, 4400))
    p, q = s.turn(250), s.turn(500)
    await s.wave(p, q)
    await s.end(p)
    await s.end(q)
    final = await s.end(b, (0, 540))
    s.ms += 430
    for msg in [old, final]:
        await s.router.release(msg)
    await s.wave(s.turn(180), s.turn(315))
    await s.drain()
    for result in ["aborted", "not_sent", "failed"]:
        r = s.turn(40, sid)
        await s.wave(r)
        await s.end(r, (0, 4000), result)
        await s.wave(s.turn(250), s.turn(500))
        await s.drain()


async def publication_history(_):
    for action in ["resume", "publish", "close"]:
        s = await Scene.create()
        sid = uuid4().hex
        r = s.turn(80, sid)
        await s.wave(r)
        await s.state("PAUSED")
        await s.wave(r)
        await s.reject("PAUSED", r, s.turn(11))
        await s.end(r, (0, 4100))
        await s.state("READY", int(action == "publish"))
        if action == "close":
            await s.close(sid)
        await s.wave(s.turn(310), s.turn(600))
        await s.drain()
        if action != "close":
            await s.wave(s.turn(30, sid))
            await s.drain()


async def atomic_recovery(_):
    s = await Scene.create()
    a, b = uuid4().hex, uuid4().hex
    r, t = s.turn(23, a), s.turn(37, b)
    await s.wave(r, t)
    await s.end(r, (0, 3600))
    x, y = s.turn(17, a), s.turn(25, uuid4().hex)
    await s.reject("REQUEST_CONFLICT", x, y, t.model_copy(update={"work_ms": 38}))
    await s.reject("REQUEST_FINISHED", x, y, r)
    owner = s.sessions[b]
    await s.health(owner, False)
    await s.reject("UNAVAILABLE", x, y, s.turn(60, b))
    await s.health(owner, True)
    await s.wave(s.turn(37), s.turn(400))
    await s.wave(t, x, y)
    await s.drain()
    live = s.turn(61, a)
    await s.wave(live)
    await s.router.close_session(s.api.CloseSession(**s.identity, session_id=a))
    # A closed session can retire its binding now or on the final release.
    expect(
        await s.router.acquire_wave([live]) == [s.active[live.request_id][1]],
        "Closed session lost its active grant",
    )
    await routing_error(
        s.router.acquire_wave([live, s.turn(10), s.turn(45, a)]), "SESSION_CLOSED"
    )
    s.sessions.pop(a)
    await s.end(live, (0, 3100))
    await s.wave(s.turn(25), s.turn(55))
    await s.drain()


PLACEMENT_CASES = (
    joint_partition,
    heterogeneous_rates,
    session_constraints,
    elapsed_work,
    return_window,
    sibling_release,
    publication_history,
    atomic_recovery,
)
