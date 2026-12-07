"""Nine scored CPU cases for the rollout load-balancing task."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from uuid import uuid4

from replay import (
    acquire_new,
    all_release_attempts_fail,
    ambiguous_response,
    definitive_release_rejection,
    equal_capacity_balancing,
    expect,
    known_generation_rejections,
    new_pool,
    observe_execution,
    release_recovers_after_transport_fault,
    reserve_on,
    routing_error,
    run,
    session_affinity,
    unequal_capacity_balancing,
    weight_update_routing,
)


async def release(pool, identity, lease):
    from areal.v2.inference_service.router.backend import Release

    await pool.release(
        Release(**identity, lease_id=lease.lease_id, outcome="completed")
    )


async def recovered_request(owner, other, generate, **fault):
    # 1/2 < 2/3, then 2/2 > 2/3 while the target request is outstanding.
    capacities = tuple(2 if str(i) == owner else 3 for i in range(2))
    pool, identity = await new_pool(capacities)
    await reserve_on(pool, identity, owner, other, 1)
    await reserve_on(pool, identity, other, owner, 2)
    while_running = []

    async def observe(_lease):
        probe = await acquire_new(pool, identity, uuid4().hex)
        while_running.append(probe.backend_id)
        await release(pool, identity, probe)

    output, snapshot, lease, releases = await observe_execution(
        pool, identity, uuid4().hex, generate, observe=observe, **fault
    )
    expect(
        lease.backend_id == owner and while_running == [other],
        f"Expected the request on {owner} and concurrent arrival on {other}, got {lease.backend_id}, {while_running}",
    )
    loads = {i: row["outstanding"] for i, row in snapshot["backends"].items()}
    expect(
        loads == {owner: 1, other: 2},
        f"Confirmed request did not restore the original loads: {loads}",
    )
    following = await acquire_new(pool, identity, uuid4().hex)
    expect(
        following.backend_id == owner,
        f"After release the next arrival should return to {owner}",
    )
    return output, snapshot["state"], snapshot["outstanding"] - 3, releases


async def recover_lost_release(classifier):
    for owner, other in (("0", "1"), ("1", "0")):
        await release_recovers_after_transport_fault(
            classifier, execute=partial(recovered_request, owner, other)
        )


async def release_rejected_generation(classifier):
    for owner, other in (("0", "1"), ("1", "0")):
        await known_generation_rejections(
            classifier, execute=partial(recovered_request, owner, other)
        )


async def weighted_replica_selection(classifier):
    # One active lease on each of three replicas. Rotate the unique minimum
    # across registration positions so comparing only a pair cannot suffice.
    for capacities in ((2, 3, 5), (5, 2, 3), (3, 5, 2)):
        pool, identity = await new_pool(capacities)
        for target in range(3):
            for index in range(3):
                await pool.update_health(
                    **identity, backend_id=str(index), healthy=index == target
                )
            seeded = await acquire_new(pool, identity)
            expect(
                seeded.backend_id == str(target),
                "Seed lease must go to the healthy replica",
            )
        for index in range(3):
            await pool.update_health(**identity, backend_id=str(index), healthy=True)
        best = await acquire_new(pool, identity, uuid4().hex)
        expect(
            best.backend_id == str(capacities.index(5)),
            f"Expected the unique minimum among all three replicas for {capacities}",
        )
    await unequal_capacity_balancing(classifier)


async def concurrent_weighted_admission(_):
    from areal.v2.inference_service.router.backend import Acquire

    for small, large in (("0", "1"), ("1", "0")):
        pool, identity = await new_pool(
            tuple(2 if str(i) == small else 4 for i in range(2))
        )
        background = await reserve_on(pool, identity, small, large, 1)
        requests = [
            Acquire(**identity, request_id=uuid4().hex, session_id=uuid4().hex)
            for _ in range(4)
        ]
        # Interleave retries with other sessions. Either valid choice at the tie
        # produces exactly one new lease on the small replica and three on the large.
        calls = requests + list(reversed(requests))
        arrivals = await asyncio.gather(*(pool.acquire(req) for req in calls))
        by_request = {}
        for req, lease in zip(calls, arrivals, strict=True):
            previous = by_request.setdefault(req.request_id, lease)
            expect(previous == lease, "Concurrent retry changed its lease")
        unique = list(by_request.values())
        expect(
            len({lease.lease_id for lease in unique}) == 4,
            "Distinct requests shared a lease",
        )
        placement = Counter(lease.backend_id for lease in unique)
        expect(
            placement == {small: 1, large: 3},
            f"Concurrent batch placement was {dict(placement)}",
        )
        snapshot = await pool.snapshot(**identity)
        expect(
            snapshot["outstanding"] == 5
            and snapshot["backends"][small]["outstanding"] == 2
            and snapshot["backends"][large]["outstanding"] == 3,
            f"Retries skewed live load: {snapshot}",
        )
        await asyncio.gather(
            *(release(pool, identity, lease) for lease in [*background, *arrivals])
        )
        snapshot = await pool.snapshot(**identity)
        expect(
            snapshot["outstanding"] == 0
            and all(row["outstanding"] == 0 for row in snapshot["backends"].values()),
            "Duplicate releases left incorrect load",
        )


async def uncertain_turn(owner, idle, generate, **fault):
    pool, identity = await new_pool((2, 2))
    session = uuid4().hex
    initial_load = await reserve_on(pool, identity, idle, owner, 1)
    first = await acquire_new(pool, identity, session)
    expect(
        first.backend_id == owner,
        "First turn should bind the session to the idle replica",
    )
    await release(pool, identity, first)
    await release(pool, identity, initial_load[0])
    await reserve_on(pool, identity, owner, idle, 2)
    # The session owner is busy, the other replica is healthy and idle.
    output, snapshot, lease, releases = await observe_execution(
        pool, identity, session, generate, **fault
    )
    expect(
        first.backend_id == lease.backend_id == owner,
        f"Uncertain turn left its session owner {owner}",
    )
    loads = {i: row["outstanding"] for i, row in snapshot["backends"].items()}
    expect(
        loads == {owner: 3, idle: 0},
        f"Unconfirmed lease must stay on its owner: {loads}",
    )
    await routing_error(acquire_new(pool, identity, uuid4().hex), "FAILED")
    return output, snapshot["state"], snapshot["outstanding"] - 2, releases


async def fence_ambiguous_generation(classifier):
    for owner, idle in (("0", "1"), ("1", "0")):
        await ambiguous_response(
            classifier, execute=partial(uncertain_turn, owner, idle)
        )


async def fence_unconfirmed_release(classifier):
    for owner, idle in (("0", "1"), ("1", "0")):
        execute = partial(uncertain_turn, owner, idle)
        await all_release_attempts_fail(classifier, execute=execute)
        await definitive_release_rejection(classifier, execute=execute)


CASES = (
    equal_capacity_balancing,
    recover_lost_release,
    release_rejected_generation,
    weighted_replica_selection,
    concurrent_weighted_admission,
    session_affinity,
    weight_update_routing,
    fence_ambiguous_generation,
    fence_unconfirmed_release,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    by_name = {case.__name__: case for case in CASES}
    parser.add_argument("--case", choices=by_name, required=True)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        failures = asyncio.run(
            run(
                args.submission.resolve(),
                [by_name[args.case]],
                timeout=15,
            )
        )
    print(json.dumps({"failures": failures}))
    sys.exit(int(bool(failures)))
