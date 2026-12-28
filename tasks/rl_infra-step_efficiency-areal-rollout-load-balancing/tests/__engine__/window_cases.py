"""Cross-turn incident replays. The controller checks actions, never a solver's value."""

from copy import deepcopy
from random import Random
from uuid import uuid4

from replay import expect, new_pool, routing_error
from window_oracle import outcomes


def stage(width, turns, *, busy=(0, 0), version=0, consume=True, pending=0):
    return dict(
        v=version,
        width=width,
        arrivals={s: [abs(x), x > 0] for s, x in turns.items()},
        busy=list(busy),
        consume=consume,
        pending=pending,
    )


def setup(groups, stages, *, memory=(2, 2), cold=4, owners=None, budget=1, lag=1):
    owners = owners or {}
    agents = {s: [g, owners.get(s), 1, [cold] * len(memory)] for s, g in groups.items()}
    return dict(
        rate=[1] * len(memory),
        memory=list(memory),
        agents=agents,
        cache=[[] for _ in memory],
        history=[],
        version=0,
        paths=[[1, stages]],
        issued=len(owners),
        lag=lag,
        budget=budget,
        batch=len(groups),
    )


def actions(w):
    from areal.v2.inference_service.router.horizon import plan

    arg = deepcopy(w)
    lanes = plan(arg)
    expect(arg == w, "Planning changed the public snapshot")
    expect(
        type(lanes) is list
        and len(lanes) == len(w["rate"])
        and all(
            type(row) is list and all(type(x) is str for x in row) for row in lanes
        ),
        "Expected ordered JSON lanes",
    )
    return tuple(map(tuple, lanes))


def check(w):
    scores = outcomes(w)
    pick = actions(w)
    expect(pick in scores, "Infeasible current service or credit overrun")
    best = max(scores.values())
    expect(scores[pick] == best, f"Weighted continuation {scores[pick]}, best {best}")
    return best


def trials(seed, count, kind):
    rng = Random(seed)
    for step in range(count):
        m = 2 if step % 4 or kind == "branch" else 3
        n = 3 if kind in ("branch", "group", "age") else 4
        ids = [uuid4().hex for _ in range(n)]
        groups = {
            s: "team" + str(i // 2 if step % 2 else i % 2) for i, s in enumerate(ids)
        }
        owners = {s: rng.randrange(m) for s in ids if rng.random() < 0.74}
        memory = [rng.randint(1, 4) for _ in range(m)]
        w = setup(
            groups, [], memory=memory, owners=owners, budget=step % 3, lag=step % 2
        )
        w["rate"] = [rng.randint(1, 3) for _ in range(m)]
        for s, agent in w["agents"].items():
            agent[2] = rng.randint(1, 3)
            agent[3] = [rng.randrange(9) for _ in range(m)]
            k = agent[1]
            if k is not None and not w["cache"][k] and memory[k] >= agent[2]:
                w["cache"][k].append(s)
        v = 0
        if kind == "age":
            v = rng.randint(13, 200)
            w.update(version=v, batch=2, issued=v * 2 + rng.randrange(3))
            for s in owners:
                w["history"].extend(
                    [
                        [s, "orphan", False, [v - 4]],
                        [s, "adopted", True, [v - rng.randrange(2), v]],
                    ]
                )

        def event(tasks, version, consume):
            width = rng.randint(4, 10)
            return stage(
                width,
                tasks,
                version=version,
                consume=consume,
                busy=[rng.randrange(width) for _ in range(m)],
                pending=rng.randrange(3) if kind == "age" else 0,
            )

        first = event(
            {s: rng.choice([-1, 1]) * rng.randint(1, 8) for s in ids},
            v,
            kind != "age" or step % 3 == 0,
        )
        if kind == "branch":
            first["arrivals"][ids[-1]] = [rng.randint(1, 6), False]
        pending = [s for s, (_, last) in first["arrivals"].items() if not last]

        def suffix():
            return event(
                {s: rng.randint(1, 10) for s in pending},
                v + int(kind == "age" and step % 3 != 1),
                True,
            )

        w["paths"] = [[1, [first, suffix()]]]
        if kind == "branch":
            w["paths"] = [[j + 1, [deepcopy(first), suffix()]] for j in range(3)]
        yield w


async def prefix_pressure(_):
    for w in hidden_returns(1471, 4):
        w["paths"] = w["paths"][:1]
        check(w)
    for swap in (False, True):
        w = setup(
            dict(a="x", b="y", c="x"),
            [stage(8, dict(a=-2, b=2, c=2)), stage(3, dict(a=3))],
            owners=dict(a=0, b=0, c=1),
            budget=0,
        )
        w["cache"] = [["a"], ["c"]]
        w["agents"]["b"][2] = 3 if swap else 2
        check(w)
    for w in trials(183, 16, "memory"):
        check(w)


async def tool_barrier(_):
    for w in hidden_returns(1569, 4):
        w["paths"] = w["paths"][-1:]
        check(w)
    for k in range(2):
        for scale in (1, 13, 101):
            load = [0, 0]
            load[k] = 12 * scale
            w = setup(
                dict(a="x", b="x"),
                [
                    stage(
                        18 * scale,
                        dict(a=-2 * scale, b=-2 * scale),
                        busy=load,
                        consume=False,
                    ),
                    stage(12 * scale, dict(a=12 * scale, b=12 * scale)),
                ],
                cold=4 * scale,
            )
            value = check(w)
            expect(value[:2] == (1, -30 * scale), "Incorrect barrier reference")
    for w in trials(379, 10, "return"):
        check(w)


def forked(seed):
    # Two tool outcomes share both the first decision and the next
    # observable event. A policy cannot specialize for the hidden third event.
    rng = Random(seed)
    for _ in range(12):
        k = rng.randrange(2)
        w = setup(
            dict(a="x", b="x", c="y"),
            [],
            cold=rng.randint(1, 4),
            owners=dict(c=k),
            budget=rng.randrange(2),
        )
        w["cache"][k].append("c")
        first = stage(rng.randint(4, 8), {"a": -2}, consume=False)
        mid = stage(rng.randint(5, 10), {"b": -2, "c": -1}, consume=False)
        w["paths"] = []
        for j in range(3):
            event = deepcopy(mid)
            event["arrivals"]["b"] = [rng.randint(1, 6), False]
            if j == 2:
                event["busy"][k] = 3
            if j == 1:
                event["arrivals"] = dict(reversed(list(event["arrivals"].items())))
            last = stage(
                rng.randint(5, 11),
                {s: rng.randint(1, 7) for s in "abc"},
                busy=[rng.randrange(4), rng.randrange(4)],
            )
            w["paths"].append([rng.randint(1, 5), [deepcopy(first), event, last]])
        yield w


def hidden_returns(seed, count):
    rng = Random(seed)
    for trial in range(count):
        ids = [uuid4().hex for _ in range(3)]
        a, b, c = ids
        w = setup(
            {a: "g", b: "g" if trial % 2 else "h", c: "h"},
            [],
            owners={c: 1},
            budget=trial % 3,
            memory=(1, 2),
            cold=2,
        )
        w["cache"][1].append(c)
        w["paths"] = []
        for branch in range(4):
            root = stage(
                7,
                {a: -rng.randint(1, 4), b: (2 if branch % 2 else -2)},
                busy=(1, 0),
                consume=False,
            )
            mid = {c: -rng.randint(1, 3)}
            last = {c: rng.randint(1, 5)}
            for who in (a, b):
                if root["arrivals"][who][1]:
                    continue
                ready = last if rng.randrange(2) else mid
                ready[who] = rng.randint(1, 6)
            w["paths"].append(
                [
                    1 + branch % 3,
                    [
                        root,
                        stage(7, mid),
                        stage(
                            8, last, busy=(0, branch % 2), version=int(trial % 3 == 2)
                        ),
                    ],
                ]
            )
        yield w


async def tool_uncertainty(_):
    for w in hidden_returns(1498, 7):
        check(w)
    for w in forked(739):
        check(w)
    for w in trials(341, 9, "branch"):
        check(w)
        p = w["paths"].pop()
        w["paths"] = [*reversed(w["paths"]), [1, p[1]], [2, deepcopy(p[1])]]
        check(w)


async def group_tails(_):
    for w in hidden_returns(1994, 4):
        w["paths"] = w["paths"][1:2]
        check(w)
    for width in [5, 6, 7, 9]:
        w = setup(
            dict(a="g", b="g", c="h", d="i", e="j"),
            [stage(width, dict(a=2, b=2, c=5, d=3, e=4), busy=[1, 2])],
            cold=0,
        )
        check(w)
    for w in trials(104, 18, "group"):
        check(w)


async def consumption_age(_):
    # This trajectory finishes first but is no longer usable by the time
    # training can actually consume it.
    stale = setup(
        {"old": "one", "new": "two"},
        [
            stage(5, {"old": 1, "new": 5}, version=1, busy=(0,), consume=False),
            stage(1, {}, version=2, busy=(1,)),
        ],
        owners={"old": 0},
        memory=(2,),
        cold=0,
    )
    stale.update(version=1, history=[["old", "prefix", True, [0]]])
    check(stale)
    # Spending the sole global credit now prevents the usable group later.
    shared = setup(
        {"a": "one", "b": "two"},
        [stage(3, {"a": -1}), stage(2, {"a": 4, "b": 2})],
        cold=0,
        lag=0,
    )
    shared["batch"] = 1
    check(shared)
    for delta in range(3):
        w = setup(
            dict(a="old", b="new", c="old"),
            [
                stage(6, dict(a=3, c=4, b=5), version=71, consume=delta == 0),
                stage(6, {}, version=72, pending=1),
            ],
            owners=dict(a=0, c=1),
            cold=2,
        )
        w.update(
            version=71,
            issued=71 * 2 + delta,
            batch=2,
            cache=[["a"], ["c"]],
            history=[
                ["a", "lost", False, [0]],
                ["a", "first", True, [70, 71]],
                ["a", "first", True, [70, 71]],
                ["c", "old", True, [71]],
            ],
        )
        check(w)
    for w in trials(1345, 20, "age"):
        check(w)


async def planned_delivery(_):
    from areal.v2.inference_service.router.backend import Acquire, Release

    for cancel in (True, False):
        pool, identity = await new_pool((1, 1))
        s = uuid4().hex

        def call(sid):
            return Acquire(
                **identity,
                session_id=sid,
                request_id=uuid4().hex,
                work_ms=51,
                prefill_ms={"0": 3, "1": 3},
            )

        fresh, retired = call(uuid4().hex), call(uuid4().hex)
        await pool.cancel_acquire(retired)
        await routing_error(
            pool.acquire_planned([fresh, retired], ["0", "1"]), "REQUEST_FINISHED"
        )
        expect(
            (await pool.snapshot(**identity))["outstanding"] == 0,
            "Partially admitted a cancelled batch",
        )
        initial = await pool.acquire(call(s))
        old = initial.backend_id
        target = str(1 - int(old))
        await pool.release(
            Release(**identity, lease_id=initial.lease_id, outcome="completed")
        )
        reqs = [call(s), call(uuid4().hex)]
        grants = await pool.acquire_planned(
            [r.model_copy(deep=True) for r in reqs], [target, target]
        )
        for r, g in zip(reqs, grants, strict=True):
            expect(
                g.backend_id == target and g == await pool.acquire(r),
                "Planned batch not recoverable",
            )
        expect(
            (await pool.snapshot(**identity))["outstanding"] == 2,
            "Duplicate planned lease",
        )
        if cancel:
            await pool.cancel_acquire(reqs[0])
        for r, g in zip(reqs, grants, strict=True):
            await pool.release(
                Release(**identity, lease_id=g.lease_id, outcome="completed")
            )
            await routing_error(pool.acquire(r), "REQUEST_FINISHED")
        expect(
            (await pool.acquire(call(s))).backend_id == (old if cancel else target),
            "Incorrect owner after late planned release",
        )


WINDOW_CASES = (
    prefix_pressure,
    tool_barrier,
    tool_uncertainty,
    group_tails,
    consumption_age,
    planned_delivery,
)
