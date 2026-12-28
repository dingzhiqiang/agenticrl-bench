"""Audit the verifier and a solved submission against direct enumeration."""

import argparse
import asyncio
import random
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from uuid import uuid4


def brute_force(base, caps, jobs):
    best = None
    for assignment in product(caps, repeat=len(jobs)):
        work = base.copy()
        for owner, size in zip(assignment, jobs, strict=True):
            work[owner] += size
        peak = max(Fraction(work[k], c) for k, c in caps.items())
        if best is None or peak < best:
            best = peak
    return best


async def main(submission):
    sys.path.insert(0, str(submission.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/__engine__"))
    from migration import History
    from placement import Scene, optimum

    rng = random.Random(20261223)
    total = 0
    for m in range(1, 5):
        for n in range(6):
            for _ in range(50):
                s = await Scene.create([rng.randint(1, 7) for _ in range(m)])
                # Pin a distinct pre-existing turn to each replica using only
                # public health transitions. No knowledge of solver tie breaks.
                base = Counter()
                for k in s.caps:
                    for j in s.caps:
                        await s.health(j, j == k)
                    base[k] = rng.randint(1, 5000)
                    await s.wave(s.turn(base[k], uuid4().hex))
                for k in s.caps:
                    await s.health(k, True)
                costs = [rng.randint(1, 5000) for _ in range(n)]
                target = brute_force(base, s.caps, costs)
                assert optimum(base, s.caps, costs) == target
                if costs:
                    grants = await s.wave(*(s.turn(x) for x in costs))
                    for g, x in zip(grants, costs, strict=True):
                        base[g.backend_id] += x
                    assert (
                        max(Fraction(base[k], c) for k, c in s.caps.items()) == target
                    )
                total += 1
    for i in range(240):
        s = await History.create([rng.randint(1, 7) for _ in range(2 + i % 3)])
        ids = []
        for k in s.caps:
            ids.extend(await s.seed(k, 1))
        # Enumerate all legal assignments over mixed warm, cold and grouped
        # sessions with a changing migration limit, then compare all three costs.
        await s.wave(s.call(ids[0], rng.randint(1, 4900)))
        jobs = []
        for sid in ids + [uuid4().hex]:
            fees = {k: rng.randint(0, 1900) for k in s.caps}
            jobs.append(s.call(sid, rng.randint(1, 5900), fees))
            if rng.randrange(2):
                jobs.append(s.call(sid, rng.randint(1, 400), fees))
        await s.wave(*jobs, limit=i // 3 % 5)
        await s.flush()
        total += 1
    print(
        f"Verified {total} single-wave placements including empty residual assignments"
    )
    from window_cases import check, forked, hidden_returns, trials
    from window_oracle import outcomes

    tested = 0
    leaks = 0
    for windows in (
        trials(9100, 30, "group"),
        trials(8102, 30, "age"),
        trials(6002, 30, "branch"),
        hidden_returns(113, 42),
        forked(971),
        forked(507),
        forked(211),
        forked(287),
    ):
        for w in windows:
            result = check(w)
            if (
                len(w["paths"]) > 1
                and max(outcomes(w, clairvoyant=True).values()) > result
            ):
                leaks += 1
            tested += 1
    assert leaks
    print(
        f"Verified {tested} cross-turn decisions. A clairvoyant continuation changes the optimum in {leaks}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    asyncio.run(main(parser.parse_args().submission))
