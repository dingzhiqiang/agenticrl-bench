"""Exercise the submitted FastAPI Router and RouteClient through a fault relay."""

import asyncio
import json
from contextlib import asynccontextmanager
from uuid import uuid4

import aiohttp
import httpx
from aiohttp import web

from replay import Regression, acquire_new, expect, new_pool, reserve_on, routing_error

CANCEL = "/routing/cancel_acquire"


@asynccontextmanager
async def router():
    from areal.v2.inference_service.router.app import create_app
    from areal.v2.inference_service.router.config import RouterConfig

    key = uuid4().hex
    app = create_app(RouterConfig(admin_api_key=key))
    pool, identity = await new_pool((1, 1), registry=app.state.backend_registry)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://router"
    ) as api:
        yield api, key, pool, identity


async def retire_late_acquire(_):
    from areal.v2.inference_service.router.backend import SetPoolState

    async with router() as (api, key, pool, identity):
        auth = {"Authorization": f"Bearer {key}"}
        session = uuid4().hex
        request = dict(
            identity, target="backend", session_id=session, request_id=uuid4().hex
        )
        other = await acquire_new(pool, identity, session)
        active = await api.post("/route", json=request, headers=auth)
        expect(
            active.json().get("backend_id") == other.backend_id,
            "Concurrent turn migrated",
        )
        for headers, status in [({}, 401), ({"Authorization": "Bearer wrong"}, 403)]:
            reply = await api.post(CANCEL, json=request, headers=headers)
            expect(
                reply.status_code == status,
                "Cancellation must require admin credentials",
            )
        for changed, code in [
            ("run_id", "STALE_RUN"),
            ("session_id", "REQUEST_CONFLICT"),
        ]:
            reply = await api.post(
                CANCEL, json={**request, changed: uuid4().hex}, headers=auth
            )
            expect(
                reply.status_code == 409 and reply.json()["detail"]["code"] == code,
                code,
            )
        expect(
            (await pool.snapshot(**identity))["outstanding"] == 2,
            "Invalid cancellation freed a lease",
        )
        await pool.set_state(
            identity["pool_id"],
            SetPoolState(
                run_id=identity["run_id"],
                control_seq=2,
                state="PAUSED",
                weight_version=7,
            ),
        )
        late = dict(request, request_id=uuid4().hex, session_id=None)
        for body in [request, late]:
            for _ in range(2):
                reply = await api.post(CANCEL, json=body, headers=auth)
                expect(
                    reply.status_code == 200 and reply.json().get("status") == "ok",
                    "Cancellation was not acknowledged",
                )
        snapshot = await pool.snapshot(**identity)
        expect(
            snapshot["outstanding"] == 1
            and snapshot["backends"][other.backend_id]["outstanding"] == 1,
            "Cancellation must preserve a sibling turn",
        )
        await pool.set_state(
            identity["pool_id"],
            SetPoolState(
                run_id=identity["run_id"],
                control_seq=3,
                state="READY",
                weight_version=7,
            ),
        )
        for body in [request, late]:
            reply = await api.post("/route", json=body, headers=auth)
            expect(
                reply.status_code == 409
                and reply.json()["detail"]["code"] == "REQUEST_FINISHED",
                "Retired ID acquired again",
            )
            conflict = await api.post(
                CANCEL, json=dict(body, session_id=uuid4().hex), headers=auth
            )
            expect(
                conflict.status_code == 409
                and conflict.json()["detail"]["code"] == "REQUEST_CONFLICT",
                "Lost retired ID ownership",
            )
        expect(
            (await acquire_new(pool, identity)).backend_id != other.backend_id,
            "Sibling lease no longer counted",
        )


@asynccontextmanager
async def sender(intercept, *, control_timeout=3, metadata_timeout=0.4):
    """Forward loopback HTTP to the candidate app, including auth and state changes."""
    from areal.v2.inference_service.router.client import RouteClient

    async with router() as (api, key, pool, identity):

        async def relay(req):
            body = await req.json() if req.can_read_body else None

            async def forward():
                response = await api.request(
                    req.method,
                    req.path_qs,
                    json=body,
                    headers={"Authorization": req.headers.get("Authorization", "")},
                )
                return web.json_response(response.json(), status=response.status_code)

            return await intercept(req, body, forward)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", relay)
        runner = web.AppRunner(app, shutdown_timeout=0.2)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            port = runner.addresses[0][1]
            client = RouteClient(
                f"http://127.0.0.1:{port}",
                **identity,
                admin_api_key=key,
                metadata_timeout=metadata_timeout,
                control_timeout=control_timeout,
            )
            client.set_sender_state(False, 1)
            async with aiohttp.ClientSession() as http:
                yield client, http, pool, identity
        finally:
            await runner.cleanup()


async def lost_reply(mode, confirmation, expected):
    attempts, cancellations, generated = [], [], []
    cancel_attempts = []
    transports = set()

    async def intercept(req, body, forward):
        if req.path == "/route" and not cancellations:
            attempts.append(body)
            transports.add(req.transport)
            result = await forward()
            if result.status != 200:
                return result
            if mode == "disconnect":
                req.transport.abort()
                return result
            if mode == "timeout":
                await asyncio.sleep(0.9)
                return result
            if mode == "retry_budget":
                # Each attempt fits in 400 ms, but no reply can arrive within
                # the total budget. A fresh timeout per retry would generate.
                first = len(attempts) == 1
                await asyncio.sleep(0.26)
                if first:
                    req.transport.abort()
                return result
            return web.json_response({"backend_id": "incomplete"})
        if req.path == CANCEL:
            cancel_attempts.append(body)
            # Exercise an actual broken connection. Reusing it before
            # switching transports is valid within the same deadline.
            if req.transport in transports:
                req.transport.abort()
                return web.json_response({}, status=502)
            cancellations.append(body)
            if confirmation == "stale":
                return web.json_response({"detail": {"code": "STALE_RUN"}}, status=409)
            if confirmation == "pending":
                return web.json_response({"status": "pending"})
            if confirmation == "invalid":
                return web.json_response([])
        return await forward()

    async def generate(lease):
        generated.append(lease.backend_id)
        return "tokens", "completed"

    async with sender(intercept) as (client, http, pool, identity):
        await reserve_on(pool, identity, "1", "0", 2)
        await routing_error(client.execute(http, uuid4().hex, generate), expected)
        expect(
            not generated
            and 1 <= len(attempts) <= 3
            and 1 <= len(cancel_attempts) <= 3
            and cancellations,
            "Uncertain acquisition must be reconciled before generation",
        )
        expect(
            all(a == attempts[0] for a in attempts), "Changed request identity on retry"
        )
        for body in cancel_attempts:
            expect(
                all(
                    body.get(k) == attempts[0][k]
                    for k in ("pool_id", "run_id", "session_id", "request_id")
                ),
                "Cancellation changed request identity",
            )
        state = await pool.snapshot(**identity)
        expect(state["backends"]["1"]["outstanding"] == 2, "Unrelated leases released")
        if confirmation == "ok":
            expect(
                state["state"] == "READY" and state["outstanding"] == 2,
                "Cancelled admission still counts as load",
            )
            expect(
                await client.execute(http, uuid4().hex, generate) == ("tokens", 7)
                and generated == ["0"],
                "Next arrival did not reuse freed capacity exactly once",
            )
        elif confirmation == "stale":
            expect(
                len(cancellations) == 1 and state["state"] == "READY",
                "Old run failed its replacement",
            )
        else:
            expect(
                state["state"] == "FAILED" and state["outstanding"] == 3,
                "Unconfirmed cancellation reopened capacity",
            )


async def reconcile_missing_lease(_):
    for mode in ("disconnect", "incomplete", "timeout", "retry_budget"):
        await lost_reply(mode, "ok", "ACQUIRE_CANCELLED")


async def unconfirmed_cancellation(_):
    for confirmation in ("pending", "invalid", "stale"):
        code = "STALE_RUN" if confirmation == "stale" else "METADATA_UNCERTAIN"
        await lost_reply("incomplete", confirmation, code)


class Outage:
    """Observe wire responses and completed generations across caller changes."""

    def __init__(self):
        self.rejections = []
        self.generated = []
        self.unavailable = asyncio.Event()

    async def observe(self, req, body, forward):
        reply = await forward()
        if req.path == "/route" and reply.status == 503:
            self.rejections.append(json.loads(reply.text)["detail"])
            self.unavailable.set()
        return reply

    async def generate(self, lease):
        self.generated.append(lease)
        return lease.backend_id, "completed"

    async def wait_for_rejection(self, scope):
        await asyncio.wait_for(self.unavailable.wait(), 3)
        self.unavailable.clear()
        expect(
            self.rejections[-1].get("retry_key") == scope,
            f"Wrong outage scope: {self.rejections[-1]}",
        )
        # Let the sender process the delivered response before the next arrival.
        await asyncio.sleep(0.08)


async def rotate_waiter(outage, client, http, first, next_session, scope):
    from areal.v2.inference_service.router.backend import RoutingError

    task = asyncio.create_task(client.execute(http, first, outage.generate))
    try:
        await outage.wait_for_rejection(scope)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    # The next waiter arrives after the original scope's deadline. A per-call
    # timer would allow a whole new outage and a second unsuccessful probe.
    if scope != "pool":
        # Progress on another replica must not reset this owner's deadline.
        expect(
            await client.execute(http, uuid4().hex, outage.generate) == ("1", 7),
            "Unrelated work did not reach the available replica",
        )
    await asyncio.sleep(client.control_timeout + 0.1)
    previous = len(outage.rejections)
    try:
        await client.execute(http, next_session, outage.generate)
    except RoutingError as exc:
        expect(
            exc.code == "CONTROL_TIMEOUT" and getattr(exc, "retry_key", None) == scope,
            f"Lost timeout scope for {scope}: {exc}",
        )
    else:
        expect(False, "Generated during outage")
    expect(
        len(outage.rejections) - previous <= 1,
        "Changing waiters restarted the outage budget",
    )
    outage.unavailable.clear()


async def owner_outage_isolation(_):
    await partial_recovery()
    await pause_during_outage()
    outage = Outage()
    async with sender(outage.observe, control_timeout=0.6) as (
        client,
        http,
        pool,
        identity,
    ):
        first, second = uuid4().hex, uuid4().hex
        await pool.update_health(**identity, backend_id="1", healthy=False)
        for sid in (first, second):
            await client.execute(http, sid, outage.generate)
        await pool.update_health(**identity, backend_id="1", healthy=True)
        await pool.update_health(**identity, backend_id="0", healthy=False)
        await rotate_waiter(outage, client, http, first, second, "backend:0")
        state = await pool.snapshot(**identity)
        expect(
            state["state"] == "READY"
            and state["outstanding"] == 0
            and len(outage.generated) == 3,
            "An owner outage affected the healthy pool or sent a generation",
        )
        expect(
            await client.execute(http, uuid4().hex, outage.generate) == ("1", 7),
            "Healthy replica stopped serving",
        )
        # A success by another caller on the same owner clears its expired budget.
        # Permit one full probe interval after the final failed attempt.
        await asyncio.sleep(1.05)
        await pool.update_health(**identity, backend_id="0", healthy=True)
        expect(
            await client.execute(http, first, outage.generate) == ("0", 7),
            "Lost original binding",
        )
        await pool.update_health(**identity, backend_id="0", healthy=False)
        waiting = asyncio.create_task(client.execute(http, second, outage.generate))
        try:
            await outage.wait_for_rejection("backend:0")
            expect(
                not waiting.done(),
                "Recovery left the previous outage deadline in force",
            )
            expect(
                await client.execute(http, uuid4().hex, outage.generate) == ("1", 7),
                "Unrelated arrival blocked",
            )
            await pool.update_health(**identity, backend_id="0", healthy=True)
            expect(
                await waiting == ("0", 7),
                "Recovered session moved to a different owner",
            )
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
        expect(
            len(outage.generated) == 7
            and (await pool.snapshot(**identity))["outstanding"] == 0,
            "Unexpected generation count or leaked lease after recovery",
        )


async def partial_recovery():
    """The first sign of pool recovery can be a refusal from a bound owner."""
    outage = Outage()
    async with sender(outage.observe) as (client, http, pool, identity):
        session = uuid4().hex
        await pool.update_health(**identity, backend_id="1", healthy=False)
        await client.execute(http, session, outage.generate)
        await pool.update_health(**identity, backend_id="0", healthy=False)
        waiting = asyncio.create_task(client.execute(http, session, outage.generate))
        try:
            await outage.wait_for_rejection("pool")
            await pool.update_health(**identity, backend_id="1", healthy=True)
            await outage.wait_for_rejection("backend:0")
            expect(
                await client.execute(http, uuid4().hex, outage.generate) == ("1", 7)
                and not waiting.done(),
                "A recovered replica could not serve while the owner was still down",
            )
            await pool.update_health(**identity, backend_id="0", healthy=True)
            expect(
                await waiting == ("0", 7)
                and [lease.backend_id for lease in outage.generated] == ["0", "1", "0"]
                and (await pool.snapshot(**identity))["outstanding"] == 0,
                "Partial pool recovery lost a binding or leaked a reservation",
            )
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)


async def pause_during_outage():
    """An intentional training pause can outlast an entire outage budget."""
    from areal.v2.inference_service.router.backend import SetPoolState

    outage = Outage()
    async with sender(outage.observe, control_timeout=0.6) as (
        client,
        http,
        pool,
        identity,
    ):
        for backend in ("0", "1"):
            await pool.update_health(**identity, backend_id=backend, healthy=False)
        pending = asyncio.create_task(
            client.execute(http, uuid4().hex, outage.generate)
        )
        try:
            await outage.wait_for_rejection("pool")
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
                if state == "PAUSED":
                    await asyncio.sleep(client.control_timeout + 0.2)
            client.set_sender_state(False, 3)
            await outage.wait_for_rejection("pool")
            expect(not pending.done(), "The previous outage expired during training")
            await pool.update_health(**identity, backend_id="1", healthy=True)
            expect(
                await pending == ("1", 8)
                and len(outage.generated) == 1
                and (await pool.snapshot(**identity))["outstanding"] == 0,
                "A pre-pause outage prevented a clean generation on new weights",
            )
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


async def shared_owner_retries():
    """Different sessions learn the same owner is down. Count retries, not discovery."""
    outage = Outage()
    discovered = set()
    probes = []
    retry_seen = asyncio.Event()
    observing = False

    async def observe(req, body, forward):
        if observing and req.path == "/route":
            session = body["session_id"]
            if session in discovered:
                probes.append(session)
                retry_seen.set()
            discovered.add(session)
        return await outage.observe(req, body, forward)

    async with sender(observe, control_timeout=5) as (client, http, pool, identity):
        sessions = [uuid4().hex for _ in range(12)]
        await pool.update_health(**identity, backend_id="0", healthy=False)
        for session in sessions:
            await client.execute(http, session, outage.generate)
        await pool.update_health(**identity, backend_id="0", healthy=True)
        await pool.update_health(**identity, backend_id="1", healthy=False)
        observing = True
        outage.generated.clear()
        waiters = [
            asyncio.create_task(client.execute(http, session, outage.generate))
            for session in sessions
        ]
        try:
            try:
                await asyncio.wait_for(retry_seen.wait(), 3)
            except TimeoutError as exc:
                raise Regression(
                    f"No owner retry observed, {len(outage.generated)} turns generated while the owner was down"
                ) from exc
            await asyncio.sleep(0.25)
            expect(
                len(probes) == 1 and not outage.generated,
                f"A single unavailable owner received {len(probes)} concurrent retries",
            )
            observing = False
            await pool.update_health(**identity, backend_id="1", healthy=True)
            results = await asyncio.wait_for(asyncio.gather(*waiters), 6)
            expect(
                results == [("1", 7)] * len(sessions)
                and len({lease.lease_id for lease in outage.generated}) == len(sessions)
                and len(outage.generated) == len(sessions)
                and (await pool.snapshot(**identity))["outstanding"] == 0,
                "The owner recovered but its waiters did not complete exactly once",
            )
        finally:
            for task in waiters:
                task.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)


async def pool_recovery(*, late_grant):
    outage = Outage()
    granted = asyncio.Event()
    deliver = asyncio.Event()
    earlier = uuid4().hex

    rejections_at = []

    async def observe(req, body, forward):
        reply = await outage.observe(req, body, forward)
        if req.path == "/route" and reply.status == 503:
            rejections_at.append(asyncio.get_running_loop().time())
        if req.path == "/route" and body.get("session_id") == earlier:
            expect(reply.status == 200, "The earlier reservation was not granted")
            granted.set()
            await deliver.wait()
        return reply

    async with sender(observe, metadata_timeout=3) as (client, http, pool, identity):
        tasks = []

        def arrive(session):
            tasks.append(
                asyncio.create_task(client.execute(http, session, outage.generate))
            )

        try:
            if late_grant:
                arrive(earlier)
                await asyncio.wait_for(granted.wait(), 2)
            for backend in ("0", "1"):
                await pool.update_health(**identity, backend_id=backend, healthy=False)
            arrive(uuid4().hex)
            await outage.wait_for_rejection("pool")
            for _ in range(24):
                arrive(uuid4().hex)
            # This grant predates the outage. Its delayed delivery must not
            # wake the entire queue, even though the grant itself is valid.
            deliver.set()
            if late_grant:
                await asyncio.wait({tasks[0]}, timeout=0.12)
            # Also cover clients whose existing waiters sleep until their
            # next retry. The next wave must join the same outage.
            for _ in range(24):
                arrive(uuid4().hex)
            await asyncio.sleep(0.3)
            early = sum(t - rejections_at[0] < 0.8 for t in rejections_at)
            expect(
                early == 1 and len(outage.generated) <= int(late_grant),
                f"49 waiters received {early} refusals before the retry "
                f"interval (delayed earlier grant: {late_grant})",
            )
            await pool.update_health(**identity, backend_id="1", healthy=True)
            results = await asyncio.wait_for(asyncio.gather(*tasks), 6)
            expect(
                results[-49:] == [("1", 7)] * 49
                and len(outage.generated) == len(tasks)
                and len({lease.lease_id for lease in outage.generated}) == len(tasks),
                "Probe recovery lost, duplicated or shared a generation",
            )
            expect(
                (await pool.snapshot(**identity))["outstanding"] == 0,
                "Recovered pool did not drain",
            )
        finally:
            deliver.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def shared_pool_probes(_):
    await shared_owner_retries()
    await pool_recovery(late_grant=False)
    await pool_recovery(late_grant=True)
    outage = Outage()
    async with sender(outage.observe, control_timeout=0.5) as (
        client,
        http,
        pool,
        identity,
    ):
        for backend in ("0", "1"):
            await pool.update_health(**identity, backend_id=backend, healthy=False)
        await rotate_waiter(outage, client, http, uuid4().hex, uuid4().hex, "pool")
        state = await pool.snapshot(**identity)
        expect(
            state["state"] == "FAILED"
            and not outage.generated
            and state["outstanding"] == 0,
            "Exhausted pool outage must stop admissions without creating work",
        )


async def two_dropped_replies():
    """On a working third connection, make progress without replaying work."""
    for path in ("/route", "/routing/release"):
        requests = []
        calls = []

        async def intercept(req, body, forward):
            response = await forward()
            if req.path == path:
                requests.append(body)
                if len(requests) <= 2:
                    req.transport.abort()
            return response

        async def generate(lease):
            calls.append(lease.lease_id)
            return "ok", "completed"

        async with sender(intercept, metadata_timeout=2) as (
            client,
            http,
            pool,
            identity,
        ):
            result = await client.execute(http, uuid4().hex, generate)
            expect(
                result == ("ok", 7)
                and len(calls) == 1
                and len(requests) == 3
                and requests == [requests[0]] * 3
                and (await pool.snapshot(**identity))["outstanding"] == 0,
                f"{path} did not recover two lost replies exactly once",
            )
