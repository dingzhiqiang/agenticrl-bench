"""Closed-loop sequences with explicit estimates, real releases and retries."""

import asyncio
import random
from copy import copy
from itertools import permutations
from uuid import uuid4

from placement import Scene
from replay import Regression, expect


async def continuous_arrivals(_):
    rng = random.Random(7101)
    s = await Scene.create((3, 1, 2, 4))
    users = [uuid4().hex for _ in range(9)]
    for step in range(42):
        s.ms += rng.choice([1, 181, 490, 715, 1060, 2700])
        for r, _, _ in list(s.active.values()):
            if rng.random() < 0.55:
                await s.end(r, (rng.randrange(6200), rng.randrange(1, 9300)))
        group = [
            s.turn(rng.randrange(1, 7500), rng.choice(users + [None] * 5))
            for _ in range(1 + step % 6)
        ]
        if s.active and step % 3 == 1:
            group.insert(0, next(iter(s.active.values()))[0])
        await s.wave(*group, single=len(group) == 1)
    await s.drain()
    for sid in users:
        await s.close(sid)


async def synchronized_returns(_):
    s = await Scene.create((1, 2, 1))
    for step in range(6):
        ids = [uuid4().hex for _ in range(6)]
        requests = [s.turn(200 + i * 35, sid) for i, sid in enumerate(ids)]
        await s.wave(*requests)
        for i, r in enumerate(requests):
            s.ms += 90
            await s.end(r, (5300 - 90 * i, 400 + i * 320))
        for wait in [0, 490, 1460, 2200]:
            s.ms += wait
            await s.wave(*(s.turn(w) for w in (408, 733, 1270, 1960, 323)))
            await s.drain()
        s.ms += 610
        await s.wave(
            *(s.turn(90 + i * 41, sid) for i, sid in enumerate(ids)),
            s.turn(938),
            s.turn(697),
        )
        await s.drain()
        for sid in ids:
            await s.close(sid)
        s.ms += step * 20


async def concurrent_publication(_):
    s = await Scene.create((1, 1, 2))
    sid = uuid4().hex
    for epoch in range(6):
        common = s.turn(360, sid)
        batches = [
            [s.turn(124 + i), common, s.turn(535 - 10 * i), s.turn(200 + i)]
            for i in range(3)
        ]
        responses = await asyncio.gather(
            *(
                s.router.acquire_wave([r.model_copy() for r in batch])
                for batch in batches
            )
        )
        # Overlapping waves may commit in any serial order, including different ties.
        for order in permutations(range(len(batches))):
            after = copy(s)
            for name in ("issued", "active", "sessions", "forecasts"):
                setattr(after, name, getattr(s, name).copy())
            try:
                for i in order:
                    after.accept(batches[i], responses[i])
            except Regression:
                continue
            s = after
            break
        else:
            raise Regression("No legal serial order for the concurrent grants")
        s.router._clock = lambda: (s.ms + 0.01) / 1000
        await s.check()
        expect(len(s.active) == 10, "Shared request acquired more than once")
        await s.state("PAUSED")
        await s.wave(*batches[0])
        await s.drain()
        await s.state("READY", 1)
        owner = s.sessions[sid]
        await s.health(owner, False)
        await s.reject("UNAVAILABLE", s.turn(93), s.turn(29, sid))
        await s.wave(s.turn(123), s.turn(184), s.turn(67))
        await s.health(owner, True)
        await s.wave(s.turn(880, sid), s.turn(240), s.turn(400))
        await s.drain()
        s.ms += 200 * epoch


CONTINUOUS = (continuous_arrivals, synchronized_returns, concurrent_publication)
