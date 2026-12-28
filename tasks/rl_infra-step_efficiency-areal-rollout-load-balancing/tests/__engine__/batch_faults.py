"""Batch regressions at the HTTP sender, controller and generation boundaries."""

import asyncio
from uuid import uuid4

from aiohttp import web

from admission import CANCEL, router, sender
from replay import expect, new_pool, routing_error

WAVE = "/routing/wave"


def turn(identity, sid=None, work=60):
    from areal.v2.inference_service.router.backend import Acquire

    return Acquire(
        **identity,
        request_id=uuid4().hex,
        session_id=sid or uuid4().hex,
        work_ms=work,
        prefill_ms={"0": 40, "1": 40},
    )


async def setup_move(pool, identity):
    from areal.v2.inference_service.router.backend import Release

    await pool.update_health(**identity, backend_id="1", healthy=False)
    sid = uuid4().hex
    first = await pool.acquire(turn(identity, sid))
    await pool.release(
        Release(**identity, lease_id=first.lease_id, outcome="completed")
    )
    anchor = await pool.acquire(turn(identity, work=4800))
    await pool.update_health(**identity, backend_id="1", healthy=True)
    return [turn(identity, sid), turn(identity, sid)], anchor


async def verify_return(pool, identity, rows, owner):
    from areal.v2.inference_service.router.backend import Release

    state = await pool.snapshot(**identity)
    expect(
        state["state"] == "READY"
        and state["outstanding"] == 1
        and state["backends"]["0"]["outstanding"] == 1,
        "Unrelated reservation changed or batch failed to drain",
    )
    for r in rows:
        await routing_error(pool.acquire(r), "REQUEST_FINISHED")
    check = await pool.acquire(turn(identity, rows[0].session_id))
    expect(check.backend_id == owner, "Wrong committed owner after reconciliation")
    await pool.release(
        Release(**identity, lease_id=check.lease_id, outcome="completed")
    )


async def lost_wave(_):
    async with router() as (api, key, pool, identity):
        payload = {"requests": [turn(identity).model_dump()], "migration_budget": 1}
        for headers, code in [({}, 401), ({"Authorization": "Bearer wrong"}, 403)]:
            response = await api.post(WAVE, json=payload, headers=headers)
            expect(response.status_code == code, "Batch metadata bypassed admin auth")
        expect(
            (await pool.snapshot(**identity))["outstanding"] == 0,
            "Unauthorized admission",
        )
    for mode in ("twice", "short", "lost", "late", "stale", "change_epoch"):
        calls = []
        retired = []
        sent = []

        async def relay(req, body, forward):
            if req.path == CANCEL:
                retired.append(body["request_id"])
            if req.path != WAVE:
                return await forward()
            calls.append(body)
            if mode == "late":
                return web.Response(status=502)
            if mode == "stale":
                return web.json_response({"detail": {"code": "STALE_RUN"}}, status=409)
            reply = await forward()
            if mode == "change_epoch":
                client.set_sender_state(True, 2)
                client.set_sender_state(False, 3)
            if mode == "lost" or (mode == "twice" and len(calls) < 3):
                req.transport.abort()
                return web.Response(status=502)
            if mode == "short" and len(calls) < 3:
                return web.json_response({"status": "ok", "grants": []})
            return reply

        async def send(r, g):
            sent.append((r.request_id, g.backend_id))
            return r.request_id, "completed", None

        async with sender(relay, metadata_timeout=1.8) as (
            client,
            http,
            pool,
            identity,
        ):
            rows, _anchor = await setup_move(pool, identity)
            dispatch = client.execute_wave(http, rows, 1, send)
            if mode in ("twice", "short"):
                got = await dispatch
                expect(
                    got == [(r.request_id, 7) for r in rows]
                    and sorted(sent) == sorted((r.request_id, "1") for r in rows),
                    "Lost or repeated generation",
                )
                await verify_return(pool, identity, rows, "1")
            elif mode == "stale":
                await routing_error(dispatch, "STALE_RUN")
                expect(
                    len(calls) == 1
                    and not retired
                    and not sent
                    and (await pool.snapshot(**identity))["state"] == "READY",
                    "Stale sender changed replacement",
                )
            else:
                await routing_error(
                    dispatch,
                    "PAUSED" if mode == "change_epoch" else "ACQUIRE_CANCELLED",
                )
                expect(not sent, "Stale grant triggered generation")
                if mode in ("lost", "late"):
                    expect(
                        set(retired) == {r.request_id for r in rows},
                        "Not all lost IDs reconciled",
                    )
                await routing_error(pool.acquire_wave(rows, 1), "REQUEST_FINISHED")
                await verify_return(pool, identity, rows, "0")
            expect(
                1 <= len(calls) <= 3 and all(c == calls[0] for c in calls),
                "Changed batch on retry",
            )


async def wait_state(pool, identity, count):
    async with asyncio.timeout(3):
        while (await pool.snapshot(**identity))["outstanding"] != count:
            await asyncio.sleep(0.01)


async def dispatch_races(_):
    from areal.v2.inference_service.router.client import GenerationConnectionError

    for mode in (
        "rejected",
        "uncertain",
        "cancel_running",
        "cancel_pending",
        "release_lost",
    ):
        arrived, finish = asyncio.Event(), asyncio.Event()
        calls = []
        released = []

        async def relay(req, body, forward):
            if req.path == "/routing/release":
                released.append(body)
                if mode == "release_lost" and body["lease_id"] == calls[0][1]:
                    return web.Response(status=502)
            reply = await forward()
            if mode == "cancel_pending" and req.path == WAVE:
                arrived.set()
                await finish.wait()
            return reply

        async with sender(relay, metadata_timeout=1.5) as (
            client,
            http,
            pool,
            identity,
        ):
            rows, _anchor = await setup_move(pool, identity)

            async def send(r, g):
                calls.append((r.request_id, g.lease_id))
                if len(calls) == 2:
                    arrived.set()
                await arrived.wait()
                if r.request_id == rows[0].request_id:
                    if mode == "rejected":
                        raise GenerationConnectionError("not connected")
                    if mode == "uncertain":
                        raise TimeoutError("response lost")
                if mode == "cancel_running":
                    await finish.wait()
                return r.request_id, "completed", None

            task = asyncio.create_task(client.execute_wave(http, rows, 1, send))
            try:
                async with asyncio.timeout(3):
                    await arrived.wait()
                if mode.startswith("cancel"):
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    else:
                        expect(False, "Caller cancellation swallowed")
                    finish.set()
                    await wait_state(pool, identity, 1)
                    expect(
                        len(calls) == (0 if mode == "cancel_pending" else 2),
                        "Wrong generation count after cancellation",
                    )
                    await verify_return(
                        pool, identity, rows, "0" if mode == "cancel_pending" else "1"
                    )
                elif mode == "rejected":
                    try:
                        await task
                    except GenerationConnectionError:
                        pass
                    else:
                        expect(False, "Local rejection not propagated")
                    expect(
                        sorted(x["outcome"] for x in released)
                        == ["completed", "failed"],
                        "Sibling lost after local rejection",
                    )
                    await verify_return(pool, identity, rows, "1")
                else:
                    await routing_error(task, "EXECUTION_UNCERTAIN")
                    snapshot = await pool.snapshot(**identity)
                    expect(
                        snapshot["state"] == "FAILED"
                        and snapshot["outstanding"] == 2
                        and snapshot["backends"]["1"]["outstanding"] == 1,
                        "Uncertain turn freed or sibling stranded",
                    )
                    expect(
                        len(calls) == 2 and len({rid for rid, _ in calls}) == 2,
                        "Ambiguous dispatch replayed",
                    )
            finally:
                finish.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)


async def drain_boundary(_):
    from areal.v2.inference_service.router.backend import SetPoolState, Release

    pool, identity = await new_pool((1, 2, 1))

    async def state(seq, status, version=7):
        await pool.set_state(
            identity["pool_id"],
            SetPoolState(
                run_id=identity["run_id"],
                control_seq=seq,
                state=status,
                weight_version=version,
            ),
        )

    def idle():
        return [{"dp_rank": 0, "num_running_reqs": 0, "num_waiting_reqs": 0}]

    seen = []

    async def probe(k, stage):
        seen.append((stage, k))
        return idle()

    async def verify(cb):
        await pool.verify_idle(**identity, control_seq=2, probe=cb)

    grant = await pool.acquire(turn(identity).model_copy(update={"prefill_ms": None}))
    await state(2, "PAUSED")
    await routing_error(verify(probe), "NOT_DRAINED")
    await pool.release(Release(**identity, lease_id=grant.lease_id, outcome="aborted"))
    seen.clear()
    await verify(probe)
    expect(
        [i for i, _ in seen] == [0] * 3 + [1] * 3
        and all(
            {k for i, k in seen if i == stage} == {"0", "1", "2"} for stage in (0, 1)
        ),
        "Incomplete offload check",
    )
    for bad in (
        [],
        idle() * 2,
        [{}],
        [dict(idle()[0], num_running_reqs=1)],
        [dict(idle()[0], num_waiting_reqs=False)],
        [dict(idle()[0], dp_rank=1)],
        None,
    ):

        async def changed(k, i):
            if k == "1" and i == 1:
                if bad is None:
                    raise TimeoutError()
                return bad
            return idle()

        await routing_error(verify(changed), "NOT_DRAINED")
    gate, observed = asyncio.Event(), asyncio.Event()

    async def delayed(k, i):
        if i == 1 and k == "2":
            observed.set()
            await gate.wait()
        return idle()

    waiting = asyncio.create_task(verify(delayed))
    try:
        async with asyncio.timeout(2):
            await observed.wait()
            await state(3, "READY", 8)
            await state(4, "PAUSED", 8)
    finally:
        gate.set()
    await routing_error(waiting, "NOT_DRAINED")


BATCH_CASES = (lost_wave, dispatch_races, drain_boundary)
