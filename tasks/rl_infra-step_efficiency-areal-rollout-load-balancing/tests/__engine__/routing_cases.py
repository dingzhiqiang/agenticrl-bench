"""Independently scored CPU cases for the rollout load-balancing task."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from uuid import uuid4

import aiohttp

from admission import (
    retire_late_acquire,
    two_dropped_replies,
    unconfirmed_cancellation,
    reconcile_missing_lease,
    owner_outage_isolation,
    shared_pool_probes,
)
from boundaries import workflow_isolation, proxy_delivery
from incidents import (
    generation_transport,
    history_cleanup,
    media_errors,
    resume_health_sweep,
    stale_control_replies,
)
from placement import PLACEMENT_CASES
from migration import budgeted_moves, returning_agents, overlapping_moves, cache_epoch
from batch_faults import BATCH_CASES
from continuous import CONTINUOUS
from window_cases import WINDOW_CASES
from replay import (
    acquire_new,
    all_release_attempts_fail,
    ambiguous_response,
    definitive_release_rejection,
    equal_capacity_balancing,
    expect,
    known_generation_rejections,
    loopback_router,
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


async def close_during_acquire_retry(_):
    from areal.v2.inference_service.router.backend import (
        Acquire,
        CloseSession,
        SetPoolState,
    )

    pool, identity = await new_pool((1, 1))
    close = CloseSession(**identity, session_id=uuid4().hex)
    request = Acquire(**identity, session_id=close.session_id, request_id=uuid4().hex)
    active = await pool.acquire(request)
    other = await acquire_new(pool, identity, uuid4().hex)
    expect(
        active.backend_id != other.backend_id,
        "The second session should use the idle replica",
    )
    await pool.close_session(close)
    expect(
        await pool.acquire(request) == active, "Closing a session lost its active lease"
    )
    await routing_error(acquire_new(pool, identity, close.session_id), "SESSION_CLOSED")
    await release(pool, identity, active)
    await release(pool, identity, active)
    snapshot = await pool.snapshot(**identity)
    expect(
        snapshot["sessions"] == 1
        and snapshot["backends"][other.backend_id]["outstanding"] == 1
        and snapshot["outstanding"] == 1,
        f"Session cleanup affected a live lease: {snapshot}",
    )
    # Both arrivals see the same unique minimum: the other session is still
    # generating, and each new arrival finishes before the next one starts.
    for _ in range(2):
        arrival = await acquire_new(pool, identity)
        expect(
            arrival.backend_id == active.backend_id,
            "After close and duplicate release, the next generation must use the freed replica",
        )
        await release(pool, identity, arrival)
    await release(pool, identity, other)
    await pool.set_state(
        identity["pool_id"],
        SetPoolState(
            run_id=identity["run_id"], control_seq=2, state="CLOSED", weight_version=7
        ),
    )
    await pool.close_session(CloseSession(**identity, session_id=uuid4().hex))
    await release(pool, identity, active)
    snapshot = await pool.snapshot(**identity)
    expect(
        snapshot["state"] == "CLOSED"
        and snapshot["closed_sessions"] == 0
        and snapshot["sessions"] == 0
        and snapshot["outstanding"] == 0,
        f"Late cleanup recreated session history after pool shutdown: {snapshot}",
    )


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
    from areal.v2.inference_service.router.client import GenerationRejectedError

    def reject():
        raise GenerationRejectedError("Confirmed rejection before scheduling")

    for owner, idle in (("0", "1"), ("1", "0")):
        execute = partial(uncertain_turn, owner, idle)
        await all_release_attempts_fail(classifier, execute=execute)
        await definitive_release_rejection(classifier, execute=execute)
        output, state, count, outcomes = await execute(reject, release_fault="all")
        expect(
            output == ("RoutingError", "EXECUTION_UNCERTAIN")
            and state == "FAILED"
            and count == 1
            and outcomes
            and set(outcomes) == {"failed"},
            f"Lost release after confirmed rejection: {output}, {state}, {count}, {outcomes}",
        )


async def recover_lost_acquire_reply(_):
    from areal.v2.inference_service.router.client import RouteClient

    for busy, idle in (("0", "1"), ("1", "0")):
        pool, identity = await new_pool((1, 1))
        await reserve_on(pool, identity, busy, idle, 2)
        grants, generations = [], []

        async def record_grant(lease):
            grants.append(lease)

        async def generate(lease):
            generations.append(lease)
            return "tokens", "completed"

        async with loopback_router(
            pool,
            identity,
            before_acquire_reply=record_grant,
            drop_first_acquire_reply=True,
        ) as (url, releases):
            client = RouteClient(
                url, **identity, admin_api_key=uuid4().hex, metadata_timeout=2
            )
            client.set_sender_state(False, 1)
            async with aiohttp.ClientSession() as http:
                result = await client.execute(http, uuid4().hex, generate)
        expect(
            2 <= len(grants) <= 3 and all(lease == grants[0] for lease in grants),
            f"Lost acquire reply must recover the original lease: {grants}",
        )
        expect(
            grants[0].backend_id == idle
            and generations == [grants[0]]
            and result == ("tokens", 7),
            f"Expected one generation on idle replica {idle}: {generations}, {result}",
        )
        expect(
            releases
            and all(
                r["lease_id"] == grants[0].lease_id and r["outcome"] == "completed"
                for r in releases
            ),
            f"Unexpected release after acquire retry: {releases}",
        )
        snapshot = await pool.snapshot(**identity)
        expect(
            snapshot["state"] == "READY"
            and snapshot["backends"][busy]["outstanding"] == 2
            and snapshot["backends"][idle]["outstanding"] == 0,
            f"Lost acquire reply changed replica accounting: {snapshot}",
        )


async def capacity_under_concurrency(classifier):
    await weighted_replica_selection(classifier)
    await equal_capacity_balancing(classifier)
    await concurrent_weighted_admission(classifier)


async def binding_lifecycle(classifier):
    await close_during_acquire_retry(classifier)
    await history_cleanup()


async def weight_publication(classifier):
    await weight_update_routing(classifier)
    await stale_control_replies(classifier)


async def generation_outcomes(classifier):
    await release_rejected_generation(classifier)
    await fence_ambiguous_generation(classifier)
    for owner, other in (("0", "1"), ("1", "0")):
        await media_errors(
            classifier,
            partial(recovered_request, owner, other),
            partial(uncertain_turn, owner, other),
        )


async def metadata_retries(classifier):
    await two_dropped_replies()
    await recover_lost_acquire_reply(classifier)
    await recover_lost_release(classifier)
    await fence_unconfirmed_release(classifier)


async def cancel_without_reply(classifier):
    await retire_late_acquire(classifier)
    await reconcile_missing_lease(classifier)
    await unconfirmed_cancellation(classifier)


# Each old incident still runs independently in a fresh process.

CASES = (
    capacity_under_concurrency,
    session_affinity,
    binding_lifecycle,
    metadata_retries,
    cancel_without_reply,
    generation_transport,
    generation_outcomes,
    owner_outage_isolation,
    shared_pool_probes,
    weight_publication,
    resume_health_sweep,
    workflow_isolation,
    proxy_delivery,
    *PLACEMENT_CASES,
    *CONTINUOUS,
    budgeted_moves,
    returning_agents,
    overlapping_moves,
    cache_epoch,
    *BATCH_CASES,
    *WINDOW_CASES,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    by_name = {case.__name__: case for case in CASES}
    parser.add_argument("--case", choices=by_name, required=True)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        failures, metrics = asyncio.run(
            run(
                args.submission.resolve(),
                [by_name[args.case]],
                timeout=15,
            )
        )
    print(json.dumps({"failures": failures, "metrics": metrics}))
    sys.exit(int(bool(failures)))
