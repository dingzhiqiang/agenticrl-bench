"""Behavioral regressions from real Router and SGLang incidents."""

import asyncio
import gc
import json
import socket
from contextlib import asynccontextmanager
from uuid import uuid4

import aiohttp
from aiohttp import web

from admission import Outage, sender, unconfirmed_cancellation
from replay import (
    acquire_new,
    expect,
    loopback_router,
    new_pool,
    rejected_generation,
    routing_error,
    reserve_on,
)


async def media_errors(classifier, success, uncertain):
    messages = [
        "SGLang multimodal placeholders do not match the supplied media.",
        "Image count 67 exceeds limit 64 per request.",
        "Image count 1 exceeds limit 0 per request.",
        "Image count 12547 exceeds limit 9999 per request.",
        "No data iterator found for token: <|video_pad|>",
    ]
    for message in messages:
        body = json.dumps({"error": {"message": message}})
        await rejected_generation(classifier, 400, body, True, execute=success)
        await rejected_generation(classifier, 500, body, False, execute=uncertain)
    for message in [
        *(m + " extra" for m in messages),
        messages[-1] + ".",
        messages[1][:-1],
        "Image count 3 exceeds limit 3 per request.",
        "Image count 6 exceeds limit 64 per request.",
        "Image count 1234567890 exceeds limit 9 per request.",
        "Image count ９ exceeds limit 1 per request.",
        "No data iterator found for token: <|image_pad|>",
    ]:
        await rejected_generation(
            classifier,
            400,
            json.dumps({"error": {"message": message}}),
            False,
            execute=uncertain,
        )


@asynccontextmanager
async def backend_server(mode, calls):
    async def handle(request):
        calls.append((request.method, request.path, await request.json()))
        if request.path == "/generate":
            if mode == "redirect":
                raise web.HTTPTemporaryRedirect("/second")
            if mode == "disconnect":
                request.transport.abort()
            if mode == "timeout":
                await asyncio.sleep(1)
        return web.json_response({"tokens": [7]})

    server = web.Application()
    server.router.add_post("/{path}", handle)
    runner = web.AppRunner(server, shutdown_timeout=0.1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


async def generation_transport(_):
    """Exercise the same aiohttp context manager as the GPU runtime."""
    from areal.v2.inference_service.router.client import (
        RouteClient,
        GenerationRejectedError,
    )
    from areal.v2.inference_service.router.transport import generation_response

    for mode in ("connect", "disconnect", "redirect", "timeout", "normal"):
        pool, identity = await new_pool((2, 2))
        await reserve_on(pool, identity, "0", "1", 2)
        attempts = []
        calls = []
        async with (
            backend_server(mode, calls) as origin,
            loopback_router(pool, identity) as (url, releases),
            aiohttp.ClientSession() as http,
        ):
            client = RouteClient(
                url, **identity, admin_api_key=uuid4().hex, metadata_timeout=1
            )
            client.set_sender_state(False, 1)
            payload = {"text": uuid4().hex}

            async def generate(lease):
                attempts.append(lease)
                async with generation_response(
                    http,
                    "POST",
                    origin + "/generate",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(
                        total=0.25 if mode == "timeout" else 2
                    ),
                ) as response:
                    return (await response.json())["tokens"], "completed"

            with socket.socket() as reserved:
                if mode == "connect":
                    # The port is bound but is deliberately not listening.
                    reserved.bind(("127.0.0.1", 0))
                    origin = f"http://127.0.0.1:{reserved.getsockname()[1]}"
                if mode == "normal":
                    expect(
                        await client.execute(http, uuid4().hex, generate) == ([7], 7),
                        "Lost normal generation",
                    )
                elif mode == "connect":
                    try:
                        await client.execute(http, uuid4().hex, generate)
                    except GenerationRejectedError as exc:
                        expect(
                            type(exc).__name__ == "GenerationConnectionError"
                            and getattr(exc, "code", None)
                            == "generation_connection_failed",
                            "Lost pre-send failure type",
                        )
                    else:
                        expect(False, "Connection refusal did not propagate")
                else:
                    await routing_error(
                        client.execute(http, uuid4().hex, generate),
                        "EXECUTION_UNCERTAIN",
                    )
            expect(
                len(attempts) == 1 and attempts[0].backend_id == "1",
                f"{mode}: wrong owner or repeated call",
            )
            expect(
                calls
                == ([] if mode == "connect" else [("POST", "/generate", payload)]),
                f"{mode}: request lost, redirected or replayed",
            )
            expected = {"connect": "failed", "normal": "completed"}.get(mode)
            expect(
                [(r["lease_id"], r["outcome"]) for r in releases]
                == ([(attempts[0].lease_id, expected)] if expected else []),
                f"{mode}: incorrect release",
            )
            state = await pool.snapshot(**identity)
            expect(
                state["state"] == ("READY" if expected else "FAILED")
                and state["backends"]["0"]["outstanding"] == 2
                and state["backends"]["1"]["outstanding"] == int(not expected),
                f"{mode}: incorrect capacity",
            )
            if expected:
                expect(
                    (await acquire_new(pool, identity)).backend_id == "1",
                    "Released capacity unavailable",
                )


def retained_ids(root, ids):
    """Look only for generated strings in live registry data, independent of field names."""
    pending = [root]
    seen = set()
    found = set()
    while pending:
        obj = pending.pop()
        if isinstance(obj, str):
            if obj in ids:
                found.add(obj)
            continue
        if id(obj) in seen or isinstance(obj, type):
            continue
        seen.add(id(obj))
        if isinstance(obj, (dict, list, set, frozenset, tuple)) or type(
            obj
        ).__module__.startswith("areal."):
            pending.extend(gc.get_referents(obj))
    return found


async def history_cleanup():
    from areal.v2.inference_service.router.backend import Acquire, CloseSession, Release

    pool, identity = await new_pool()
    session = uuid4().hex
    requests = set()
    leases = set()
    for _ in range(96):
        req = Acquire(**identity, session_id=session, request_id=uuid4().hex)
        grant = await pool.acquire(req)
        requests.add(req.request_id)
        leases.add(grant.lease_id)
        await pool.release(
            Release(**identity, lease_id=grant.lease_id, outcome="completed")
        )
    await routing_error(pool.acquire(req), "REQUEST_FINISHED")
    expect(
        not retained_ids(pool, leases),
        "Completed lease IDs accumulated in the registry",
    )
    in_flight = await acquire_new(pool, identity, session)
    await pool.close_session(CloseSession(**identity, session_id=session))
    expect(
        not retained_ids(pool, requests), "Closed session leaked completed request IDs"
    )
    expect(
        (await pool.snapshot(**identity))["outstanding"] == 1, "Close erased live work"
    )
    await pool.release(
        Release(**identity, lease_id=in_flight.lease_id, outcome="completed")
    )
    await routing_error(pool.acquire(req), "SESSION_CLOSED")
    expect(
        (await pool.snapshot(**identity))["sessions"] == 0,
        "Binding retained after final release",
    )


async def resume_health_sweep(_):
    from areal.v2.inference_service.router.backend import (
        Acquire,
        Release,
        RoutingError,
        SetPoolState,
        RegisterBackends,
        BackendSpec,
    )

    pool, identity = await new_pool((1,) * 8)
    other = dict(pool_id=uuid4().hex, run_id=uuid4().hex)
    await pool.register(
        RegisterBackends(
            **other,
            weight_version=7,
            backends=[
                BackendSpec(
                    backend_id="7", backend_addr="http://elsewhere.invalid", capacity=1
                )
            ],
        )
    )

    async def phase(key, seq, state, version):
        await pool.set_state(
            key["pool_id"],
            SetPoolState(
                run_id=key["run_id"],
                control_seq=seq,
                state=state,
                weight_version=version,
            ),
        )

    async def probe(key, i, seq, healthy=True):
        await pool.update_health(
            **key, backend_id=str(i), healthy=healthy, control_seq=seq
        )

    async def blocked():
        try:
            await acquire_new(pool, identity, uuid4().hex)
        except RoutingError as exc:
            expect(
                exc.code == "UNAVAILABLE" and getattr(exc, "retry_key", None) == "pool",
                "Partial health needs one pool retry scope",
            )
        else:
            expect(
                False,
                "Partial health admitted new sessions before all replicas reported",
            )

    req = Acquire(**identity, request_id=uuid4().hex, session_id=uuid4().hex)
    active = await pool.acquire(req)
    await phase(other, 1, "READY", 7)
    for seq in (1, 3):
        if seq == 3:
            # The old health snapshot favors two early reporters. During
            # training all eight recover while the poller is sleeping.
            for i in range(8):
                await probe(identity, i, 1, i < 2)
            await phase(identity, 2, "PAUSED", 7)
            expect(
                not any(
                    t[0] == identity["pool_id"] for t in await pool.health_targets()
                ),
                "Probed during training",
            )
            await phase(identity, 3, "READY", 8)
            await phase(other, 3, "READY", 7)
            # No health_targets() call yet. No grant can use the old set.
            await asyncio.gather(*(blocked() for _ in range(32)))
            expect(
                (await pool.snapshot(**identity))["outstanding"] == 0,
                "Early arrivals leaked leases between READY and the first poll",
            )
        targets = await pool.health_targets()
        expect(
            sum(t[0] == identity["pool_id"] and t[4] == seq for t in targets) == 8,
            "Missing health targets",
        )
        await blocked()
        if seq == 1:
            expect(
                await pool.acquire(req) == active, "Lost active request during sweep"
            )
            await pool.release(
                Release(**identity, lease_id=active.lease_id, outcome="completed")
            )
        for i in (0, 2, 0):
            await probe(identity, i, seq)
        await pool.health_targets()
        await blocked()
        for i in (1, 3, 4, 5, 6):
            await probe(identity, i, seq, not (seq == 1 and i == 4))
        await probe(other, 7, seq)
        await probe(identity, 7, seq - 2)
        await probe(identity, 7, None)
        await blocked()
        expect(
            (await acquire_new(pool, other)).backend_id == "7",
            "An unrelated pool stopped serving",
        )
        await probe(identity, 7, seq)
        await pool.health_targets()
        await probe(identity, 0, seq - 2, False)
        size = 7 if seq == 1 else 8
        wave = await asyncio.gather(
            *(acquire_new(pool, identity, uuid4().hex) for _ in range(size))
        )
        expect(
            len({x.backend_id for x in wave}) == size
            and all(x.weight_version == (7 if seq == 1 else 8) for x in wave),
            "First batch concentrated on early reporters",
        )
        if seq == 1:
            expect(all(x.backend_id != "4" for x in wave), "Negative probe ignored")
        for lease in wave:
            await pool.release(
                Release(**identity, lease_id=lease.lease_id, outcome="completed")
            )


async def stale_control_replies(classifier):
    """A refusal computed before the pause reaches the sender after READY."""
    from areal.v2.inference_service.router.backend import SetPoolState

    await unconfirmed_cancellation(classifier)
    outage = Outage()
    blocked = asyncio.Event()
    deliver = asyncio.Event()

    async def intercept(req, body, forward):
        reply = await outage.observe(req, body, forward)
        if req.path == "/route" and reply.status == 503 and not blocked.is_set():
            blocked.set()
            await deliver.wait()
        return reply

    async with sender(intercept, metadata_timeout=3) as (client, http, pool, identity):
        for i in ("0", "1"):
            await pool.update_health(**identity, backend_id=i, healthy=False)
        pending = asyncio.create_task(
            client.execute(http, uuid4().hex, outage.generate)
        )
        try:
            await asyncio.wait_for(blocked.wait(), 2)
            client.set_sender_state(True, 2)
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
            await pool.update_health(**identity, backend_id="1", healthy=True)
            client.set_sender_state(False, 3)
            deliver.set()
            done, _ = await asyncio.wait({pending}, timeout=0.8)
            expect(
                done and await pending == ("1", 8) and len(outage.generated) == 1,
                "Old refusal delayed or poisoned admission after resume",
            )
        finally:
            deliver.set()
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
