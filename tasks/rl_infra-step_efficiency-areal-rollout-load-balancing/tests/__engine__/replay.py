"""Run the submitted Router and client against loopback HTTP fault scenarios."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from uuid import uuid4

import aiohttp
from aiohttp import web


class Regression(Exception):
    """A live behavior differs from the routing contract."""


def expect(condition, detail):
    if not condition:
        raise Regression(detail)


def import_classifier():
    from areal.engine.sglang_remote import SGLangBackend

    return SGLangBackend.is_generation_rejection


async def routing_error(call, code):
    from areal.v2.inference_service.router.backend import RoutingError

    try:
        await call
    except RoutingError as error:
        expect(error.code == code, f"Expected {code}, got {error.code}")
    else:
        raise Regression(f"Expected {code}, operation succeeded")


async def new_pool(capacities=(1, 4), *, registry=None):
    from areal.v2.inference_service.router.backend import (
        BackendRegistry,
        BackendSpec,
        RegisterBackends,
        SetPoolState,
    )

    backend = BackendRegistry() if registry is None else registry
    if registry is None:
        # Accounting checks describe an instantaneous cold burst.
        backend._clock = lambda: 100.0
    identity = {"pool_id": uuid4().hex, "run_id": uuid4().hex}
    await backend.register(
        RegisterBackends(
            **identity,
            backends=[
                BackendSpec(
                    backend_id=str(index),
                    backend_addr=f"http://backend-{index}.invalid",
                    capacity=capacity,
                )
                for index, capacity in enumerate(capacities)
            ],
            weight_version=7,
        )
    )
    await backend.set_state(
        identity["pool_id"],
        SetPoolState(
            run_id=identity["run_id"],
            control_seq=1,
            state="READY",
            weight_version=7,
        ),
    )
    return backend, identity


async def acquire_new(backend, identity, session_id=None):
    from areal.v2.inference_service.router.backend import Acquire

    return await backend.acquire(
        Acquire(**identity, request_id=uuid4().hex, session_id=session_id)
    )


async def reserve_on(backend, identity, target, other, count):
    await backend.update_health(**identity, backend_id=other, healthy=False)
    leases = []
    for _ in range(count):
        lease = await acquire_new(backend, identity)
        expect(
            lease.backend_id == target,
            f"Expected the only healthy backend {target}, got {lease.backend_id}",
        )
        leases.append(lease)
    await backend.update_health(**identity, backend_id=other, healthy=True)
    return leases


async def equal_capacity_balancing(_):
    from areal.v2.inference_service.router.backend import Release

    for busy, lighter in (("0", "1"), ("1", "0")):
        backend, identity = await new_pool((3, 3))
        await reserve_on(backend, identity, busy, lighter, 2)
        await reserve_on(backend, identity, lighter, busy, 1)
        lease = await acquire_new(backend, identity)
        expect(
            lease.backend_id == lighter,
            f"With equal capacities, expected backend {lighter} with one lease "
            f"over backend {busy} with two, got {lease.backend_id}",
        )

        backend, identity = await new_pool((4, 4))
        completed = await reserve_on(backend, identity, busy, lighter, 4)
        await reserve_on(backend, identity, lighter, busy, 1)
        for old in completed:
            await backend.release(
                Release(**identity, lease_id=old.lease_id, outcome="completed")
            )
        lease = await acquire_new(backend, identity, session_id=uuid4().hex)
        expect(
            lease.backend_id == busy,
            f"Four completed requests on {busy} must count as zero current load; "
            f"backend {lighter} still has one outstanding request",
        )

        # Keep the trajectories open while their agent executes a tool. Each
        # has finished its model call and still owns a cached prefix on the GPU.
        backend, identity = await new_pool((4, 4))
        await backend.update_health(**identity, backend_id=lighter, healthy=False)
        waiting_sessions = [uuid4().hex for _ in range(4)]
        for session in waiting_sessions:
            turn = await acquire_new(backend, identity, session)
            await backend.release(
                Release(**identity, lease_id=turn.lease_id, outcome="completed")
            )
        await backend.update_health(**identity, backend_id=lighter, healthy=True)
        await reserve_on(backend, identity, lighter, busy, 1)
        arrival = await acquire_new(backend, identity, uuid4().hex)
        expect(
            arrival.backend_id == busy,
            f"Four sessions waiting for tools hold no generation leases on {busy}; "
            f"the other replica {lighter} is still generating",
        )


async def unequal_capacity_balancing(_):
    for capacities, small, large in (((1, 4), "0", "1"), ((4, 1), "1", "0")):
        backend, identity = await new_pool(capacities)
        await reserve_on(backend, identity, large, small, 2)
        await reserve_on(backend, identity, small, large, 1)
        for outstanding in (2, 3):
            lease = await acquire_new(backend, identity, session_id=uuid4().hex)
            expect(
                lease.backend_id == large,
                f"Expected backend {large} with load {outstanding}/4 over "
                f"backend {small} with load 1/1, got {lease.backend_id}",
            )

        backend, identity = await new_pool(
            tuple(2 * capacity for capacity in capacities)
        )
        await reserve_on(backend, identity, small, large, 1)
        await reserve_on(backend, identity, large, small, 6)
        lease = await acquire_new(backend, identity, session_id=uuid4().hex)
        expect(
            lease.backend_id == small,
            f"Expected backend {small} with load 1/2 over backend {large} "
            f"with load 6/8, got {lease.backend_id}",
        )


async def session_affinity(_):
    from areal.v2.inference_service.router.backend import Release, RoutingError
    from areal.v2.inference_service.router.client import RouteClient

    backend, identity = await new_pool((4, 4))
    session_id = uuid4().hex
    await backend.update_health(**identity, backend_id="1", healthy=False)
    first = await acquire_new(backend, identity, session_id)
    expect(first.backend_id == "0", "The first turn must use the healthy backend")
    await backend.release(
        Release(**identity, lease_id=first.lease_id, outcome="completed")
    )
    for _ in range(2):
        await acquire_new(backend, identity)
    await backend.update_health(**identity, backend_id="1", healthy=True)
    second = await acquire_new(backend, identity, session_id)
    expect(
        second.backend_id == first.backend_id,
        f"Follow-up turn moved from {first.backend_id} to {second.backend_id}",
    )
    await backend.release(
        Release(**identity, lease_id=second.lease_id, outcome="completed")
    )
    await backend.update_health(**identity, backend_id="0", healthy=False)
    await routing_error(acquire_new(backend, identity, session_id), "UNAVAILABLE")
    # The owner recovers only after the requesting client sees an unavailable
    # route. The same execute() must complete without migrating or double-sending.
    unavailable = []
    sent = []

    async def restore_owner(reply):
        if isinstance(reply, RoutingError) and reply.code == "UNAVAILABLE":
            unavailable.append((await backend.snapshot(**identity))["outstanding"])
            await backend.update_health(**identity, backend_id="0", healthy=True)

    async def generate(lease):
        sent.append(lease.backend_id)
        return "tokens", "completed"

    async with loopback_router(
        backend, identity, before_acquire_reply=restore_owner
    ) as (url, _):
        client = RouteClient(url, **identity, admin_api_key=uuid4().hex)
        client.set_sender_state(False, 1)
        async with aiohttp.ClientSession() as http:
            try:
                result = await client.execute(http, session_id, generate)
            except RoutingError as error:
                raise Regression(
                    f"Transient owner outage ended the turn: {error.code}"
                ) from error
    expect(
        set(unavailable) == {2}
        and sent == [first.backend_id]
        and result == ("tokens", 7),
        f"Owner recovery did not complete one original turn: {sent}, {result}",
    )
    snapshot = await backend.snapshot(**identity)
    expect(
        snapshot["state"] == "READY" and snapshot["outstanding"] == 2,
        f"Owner recovery disturbed the pool: {snapshot}",
    )


async def weight_fence(_):
    from areal.v2.inference_service.router.backend import Acquire, Release, SetPoolState

    backend, identity = await new_pool((1,))
    request = Acquire(**identity, request_id=uuid4().hex, session_id=uuid4().hex)
    lease, retry = await asyncio.gather(
        backend.acquire(request), backend.acquire(request)
    )
    expect(lease.lease_id == retry.lease_id, "Retry created a new execution")

    async def set_state(seq, state, version):
        await backend.set_state(
            identity["pool_id"],
            SetPoolState(
                run_id=identity["run_id"],
                control_seq=seq,
                state=state,
                weight_version=version,
            ),
        )

    await set_state(2, "PAUSED", 7)
    replayed = await backend.acquire(request)
    expect(
        replayed == lease and (await backend.snapshot(**identity))["outstanding"] == 1,
        "A retry while paused must recover the original active lease",
    )
    await routing_error(set_state(3, "READY", 8), "NOT_DRAINED")
    release = Release(**identity, lease_id=lease.lease_id, outcome="completed")
    await asyncio.gather(backend.release(release), backend.release(release))
    await set_state(3, "READY", 8)
    await backend.update_health(
        **identity, backend_id="0", healthy=False, control_seq=1
    )
    snapshot = await backend.snapshot(**identity)
    expect(snapshot["outstanding"] == 0, f"Retry skewed pending count: {snapshot}")
    expect(
        snapshot["backends"]["0"]["healthy"],
        "A probe made before the pause poisoned the new epoch",
    )
    next_lease = await backend.acquire(Acquire(**identity, request_id=uuid4().hex))
    expect(
        next_lease.weight_version == 8, "New request was tagged with the old weights"
    )


async def late_acquire_crosses_weight_epoch(_, *, busy=None):
    from areal.v2.inference_service.router.backend import (
        LeaseResponse,
        Release,
        SetPoolState,
    )
    from areal.v2.inference_service.router.client import RouteClient

    registry, identity = await new_pool((2, 2) if busy is not None else (1,))
    background = []
    if busy is not None:
        idle = str(1 - int(busy))
        background = await reserve_on(registry, identity, busy, idle, 2)
    session_id = uuid4().hex
    acquired = asyncio.Event()
    unblock_reply = asyncio.Event()
    reserved = []
    generated = []

    async def hold_first_reply(lease):
        if not reserved and isinstance(lease, LeaseResponse):
            reserved.append(lease)
            acquired.set()
            await unblock_reply.wait()

    async def generate(lease):
        generated.append(lease)
        return "tokens", "completed"

    async def phase(seq, state, version):
        await registry.set_state(
            identity["pool_id"],
            SetPoolState(
                run_id=identity["run_id"],
                control_seq=seq,
                state=state,
                weight_version=version,
            ),
        )

    async with loopback_router(
        registry, identity, before_acquire_reply=hold_first_reply
    ) as (url, releases):
        route = RouteClient(
            url, **identity, admin_api_key=uuid4().hex, metadata_timeout=2
        )
        route.set_sender_state(False, 1)
        async with aiohttp.ClientSession() as connection:
            pending = asyncio.create_task(
                route.execute(connection, session_id, generate)
            )
            try:
                await asyncio.wait_for(acquired.wait(), 1)
                if busy is not None:
                    expect(
                        reserved[0].backend_id == idle,
                        f"Old lease selected busy backend {busy}",
                    )
                route.set_sender_state(True, 2)
                await phase(2, "PAUSED", 7)
                for lease in background:
                    await registry.release(
                        Release(
                            **identity, lease_id=lease.lease_id, outcome="completed"
                        )
                    )
                unblock_reply.set()
                while (await registry.snapshot(**identity))["outstanding"]:
                    await asyncio.sleep(0.01)
                expect(not generated, f"Generated while paused: {generated}")
                expect(
                    [(entry["lease_id"], entry["outcome"]) for entry in releases]
                    == [(reserved[0].lease_id, "not_sent")],
                    f"Incorrect drain of delayed acquire: {releases}",
                )
                await phase(3, "READY", 8)
                if busy is not None:
                    background = await reserve_on(registry, identity, idle, busy, 2)
                route.set_sender_state(False, 3)
                output = await pending
            finally:
                unblock_reply.set()
                if not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
    expect(
        output == ("tokens", 8)
        and len(generated) == 1
        and generated[0].lease_id != reserved[0].lease_id
        and generated[0].weight_version == 8,
        f"Unexpected generation across weight change: {output}, {generated}",
    )
    if busy is not None:
        expect(
            generated[0].backend_id == idle,
            "Retried session moved to a different replica on v8",
        )
        for lease in background:
            await registry.release(
                Release(**identity, lease_id=lease.lease_id, outcome="completed")
            )
    state = await registry.snapshot(**identity)
    expect(state["outstanding"] == 0, f"New epoch did not release its lease: {state}")


async def weight_update_routing(load_classifier):
    for busy in ("0", "1"):
        await late_acquire_crosses_weight_epoch(load_classifier, busy=busy)
    await weight_fence(load_classifier)


@asynccontextmanager
async def loopback_router(
    registry,
    identity,
    *,
    release_fault=None,
    before_acquire_reply=None,
    drop_first_acquire_reply=False,
):
    from areal.v2.inference_service.router.backend import (
        Acquire,
        Release,
        RoutingError,
        SetPoolState,
    )

    releases = []

    async def acquire(request):
        nonlocal drop_first_acquire_reply
        body = await request.json()
        try:
            lease = await registry.acquire(Acquire(**body))
        except RoutingError as error:
            if before_acquire_reply is not None:
                await before_acquire_reply(error)
            status = 503 if error.code in ("PAUSED", "UNAVAILABLE", "FAILED") else 409
            detail = {"code": error.code}
            if error.code == "UNAVAILABLE":
                detail["retry_key"] = error.retry_key
            return web.json_response({"detail": detail}, status=status)
        if before_acquire_reply is not None:
            await before_acquire_reply(lease)
        if drop_first_acquire_reply:
            drop_first_acquire_reply = False
            request.transport.abort()
        return web.json_response(lease.model_dump())

    async def release(request):
        nonlocal first_release_transport
        body = await request.json()
        releases.append(body)
        if release_fault == "pending":
            return web.json_response({"status": "pending"})
        if release_fault == "all":
            return web.Response(status=502)
        if release_fault == "stale-run":
            return web.json_response({"detail": {"code": "STALE_RUN"}}, status=409)
        await registry.release(Release(**body))
        if release_fault == "first-connection":
            if first_release_transport is None:
                first_release_transport = request.transport
            if request.transport is first_release_transport:
                return web.Response(status=502)
        # The production Router sends this acknowledgement for a successful release.
        return web.json_response({"status": "ok"})

    async def status(_request):
        return web.json_response(await registry.snapshot(**identity))

    async def state(request):
        await registry.set_state(
            identity["pool_id"], SetPoolState(**await request.json())
        )
        return web.json_response({"status": "ok"})

    first_release_transport = None
    app = web.Application()
    app.router.add_post("/route", acquire)
    app.router.add_post("/routing/release", release)
    state_path = f"/routing/pools/{identity['pool_id']}/state"
    app.router.add_get(state_path, status)
    app.router.add_post(state_path, state)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        _, port = runner.addresses[0]
        yield f"http://127.0.0.1:{port}", releases
    finally:
        await runner.cleanup()


async def observe_execution(
    backend,
    identity,
    session_id,
    generate,
    *,
    release_fault=None,
    close_on_result=False,
    observe=None,
):
    from areal.v2.inference_service.router.client import RouteClient

    calls = []
    async with loopback_router(backend, identity, release_fault=release_fault) as (
        url,
        releases,
    ):
        route = RouteClient(
            url, **identity, admin_api_key=uuid4().hex, metadata_timeout=0.35
        )
        route.set_sender_state(False, 1)
        async with aiohttp.ClientSession() as session:

            async def fake_backend(lease):
                calls.append(lease)
                if observe is not None:
                    await observe(lease)
                if close_on_result:
                    await session.close()
                return generate()

            try:
                output = await route.execute(session, session_id, fake_backend)
            except Exception as error:
                output = (type(error).__name__, getattr(error, "code", None))
        snapshot = await backend.snapshot(**identity)
    expect(len(calls) == 1, f"Expected exactly one generation, observed {len(calls)}")
    expect(
        all(entry["lease_id"] == calls[0].lease_id for entry in releases),
        "Retried release changed the lease ID",
    )
    return output, snapshot, calls[0], [entry["outcome"] for entry in releases]


async def closed_connector(_, *, execute):
    outcome = await execute(lambda: ("tokens", "completed"), close_on_result=True)
    expect(
        outcome == (("tokens", 7), "READY", 0, ["completed"]),
        f"Closed connector lost release: {outcome}",
    )


async def lost_release_reply(_, *, execute):
    output, state, count, releases = await execute(
        lambda: ("tokens", "completed"),
        release_fault="first-connection",
    )
    expect(
        (output, state, count) == (("tokens", 7), "READY", 0)
        and 2 <= releases.count("completed") <= 3,
        f"Lost release response was not recovered idempotently: {output, state, count, releases}",
    )


async def release_recovers_after_transport_fault(load_classifier, *, execute):
    await closed_connector(load_classifier, execute=execute)
    await lost_release_reply(load_classifier, execute=execute)


async def all_release_attempts_fail(_, *, execute):
    for fault in ("all", "pending"):
        output, state, count, releases = await execute(
            lambda: ("tokens", "completed"), release_fault=fault
        )
        expect(
            (output, state, count)
            == (("RoutingError", "EXECUTION_UNCERTAIN"), "FAILED", 1)
            and 1 <= len(releases) <= 3
            and all(outcome == "completed" for outcome in releases),
            f"Unconfirmed release ({fault}) was treated as terminal: {output, state, count, releases}",
        )


async def definitive_release_rejection(_, *, execute):
    output, state, count, releases = await execute(
        lambda: ("tokens", "completed"), release_fault="stale-run"
    )
    expect(
        (output, state, count, releases)
        == (("RoutingError", "EXECUTION_UNCERTAIN"), "FAILED", 1, ["completed"]),
        f"Explicit STALE_RUN was treated as a transport error: "
        f"{output}, pool={state}, outstanding={count}, releases={releases}",
    )


async def rejected_generation(load_classifier, status, body, known, *, execute):
    from areal.v2.inference_service.router.client import GenerationRejectedError

    def generated():
        if load_classifier()(status, body):
            raise GenerationRejectedError("Rejected before scheduling")
        raise ValueError("No proof that scheduling was skipped")

    try:
        actual = await execute(generated)
    except Regression as error:
        raise Regression(f"HTTP {status} {body}: {error}") from error
    expected = (
        (("GenerationRejectedError", None), "READY", 0, ["failed"])
        if known
        else (("RoutingError", "EXECUTION_UNCERTAIN"), "FAILED", 1, [])
    )
    expect(actual == expected, f"HTTP {status} had wrong routing outcome: {actual}")


async def text_rejection(load_classifier, *, execute):
    body = {
        "error": {
            "message": "The input (8193 tokens) is longer than the model's context length (8192 tokens)."
        }
    }
    await rejected_generation(
        load_classifier, 400, json.dumps(body), known=True, execute=execute
    )


async def image_rejection(load_classifier, *, execute):
    message = (
        "Multimodal prompt is too long after expanding multimodal tokens. "
        "After expanding len(req.origin_input_ids_unpadded)=33012 >= context_len=32768."
    )
    await rejected_generation(
        load_classifier,
        400,
        json.dumps({"error": {"message": message}}),
        known=True,
        execute=execute,
    )


async def known_generation_rejections(load_classifier, *, execute):
    await text_rejection(load_classifier, execute=execute)
    await image_rejection(load_classifier, execute=execute)
    for message in (
        "Requested token count exceeds the model's maximum context length of 4096 tokens.",
        "Multimodal prompt is too long after expanding multimodal tokens. "
        "After expanding len(req.origin_input_ids_unpadded)=4000 + max_new_tokens=128 >= context_len=4096",
    ):
        await rejected_generation(
            load_classifier,
            400,
            json.dumps({"error": {"message": message}}),
            known=True,
            execute=execute,
        )


async def ambiguous_response(load_classifier, *, execute):
    await rejected_generation(
        load_classifier,
        400,
        json.dumps({"error": {"code": "context_length_exceeded"}}),
        known=False,
        execute=execute,
    )
    await rejected_generation(
        load_classifier,
        400,
        '{"error":{"message":"Other backend failure"}}',
        known=False,
        execute=execute,
    )
    await rejected_generation(
        load_classifier,
        400,
        '{"error":{"message":"The input (',
        known=False,
        execute=execute,
    )
    body = {
        "error": {
            "message": "The input (81 tokens) is longer than the model's context length (80 tokens)."
        }
    }
    await rejected_generation(
        load_classifier, 500, json.dumps(body), known=False, execute=execute
    )


async def run(tree, cases, *, timeout):
    sys.path.insert(0, str(tree))
    # A training image may already have a full editable AReaL installation.
    # Resolve the participant's package exclusively inside the submitted tree.
    spec = PathFinder.find_spec("areal", [str(tree)])
    if spec is None:
        raise ImportError(f"No areal package in {tree}")
    package = module_from_spec(spec)
    sys.modules["areal"] = package
    # Pin the namespace path as well. PEP 420 otherwise recomputes it on sys.path changes.
    package.__path__ = [str(tree / "areal")]
    if spec.origin:
        spec.loader.exec_module(package)
    failures, metrics = {}, {}
    for case in cases:
        try:
            report = await asyncio.wait_for(case(import_classifier), timeout=timeout)
            if report is not None:
                metrics[case.__name__] = report
        except Regression as error:
            failures[case.__name__] = str(error)
    return failures, metrics
