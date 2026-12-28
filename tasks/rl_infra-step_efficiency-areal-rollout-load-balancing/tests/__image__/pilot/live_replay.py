"""Paired two-GPU SGLang replay through the candidate's real Router and client."""

import argparse
import asyncio
import json
import math
from traffic import aggregate, episode
import os
import re
import socket
import statistics
import subprocess
import sys
import time

from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import uuid4

import aiohttp


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def wait_for_backend(session, url, process):
    async with asyncio.timeout(600):
        while process.poll() is None:
            try:
                async with session.get(f"{url}/health", timeout=4) as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"SGLang process exited during startup: rc={process.returncode}")


async def generate(http, url, text, tokens, *, audit=False):
    async with http.post(
        f"{url}/generate",
        json={
            "text": text,
            "return_logprob": audit,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": tokens,
                "ignore_eos": True,
            },
        },
    ) as response:
        response.raise_for_status()
        payload = await response.json()
    meta = payload["meta_info"]
    if meta["completion_tokens"] != tokens:
        raise RuntimeError(
            f"Expected {tokens} generated tokens, got {meta['completion_tokens']}"
        )
    if audit:
        rows = meta["output_token_logprobs"]
        if len(rows) != tokens or any(
            not math.isfinite(r[0]) or type(r[1]) is not int for r in rows
        ):
            raise RuntimeError("Incomplete token or log probability record")
    return dict(meta, excerpt=payload["text"][:80])


@asynccontextmanager
async def router_service():
    import uvicorn

    from areal.v2.inference_service.router.app import create_app
    from areal.v2.inference_service.router.config import RouterConfig

    key = uuid4().hex
    port = free_port()
    app = create_app(RouterConfig(admin_api_key=key))
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"
        )
    )
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(10):
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Router exited before startup")
                await asyncio.sleep(0.02)
        yield app.state.backend_registry, key, f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def wait_for_busy(http, url, inflight, tasks):
    # With SGLang metrics enabled, confirm both long requests entered the scheduler.
    async with asyncio.timeout(12):
        while all(not task.done() for task in tasks):
            async with http.get(f"{url}/metrics") as response:
                response.raise_for_status()
                body = await response.text()
            counts = re.findall(
                r"^sglang:num_running_reqs(?:\{[^\n]*\})? ([0-9.]+)$", body, flags=re.M
            )
            if counts and sum(map(float, counts)) >= inflight:
                return
            await asyncio.sleep(0.025)
    raise RuntimeError("Could not verify the intended busy-backend starting condition")


async def exact_wave(http, registry, identity, endpoints, reverse):
    """Check one joint grant, then execute every reserved turn on its owner."""
    from areal.v2.inference_service.router.backend import Acquire, CloseSession, Release

    profile = Path(__file__).with_name(os.environ["BENCH_WORKLOAD"] + ".json")
    budgets = json.loads(profile.read_text())["wave_tokens"]
    if reverse:
        budgets.reverse()
    # A fixed estimate of 10 ms per token, independent of measured GPU speed.
    costs = [10 * b for b in budgets]
    sums = {0}
    for cost in costs:
        sums |= {x + cost for x in sums}
    # Both capacities are 2, so the same numerator minimizes normalized peak.
    optimum = min(max(x, sum(costs) - x) for x in sums)
    requests = [
        Acquire(
            **identity, request_id=uuid4().hex, session_id=uuid4().hex, work_ms=cost
        )
        for cost in costs
    ]
    grants = await registry.acquire_wave([r.model_copy() for r in requests])
    loads = [0, 0]
    if len(grants) != len(requests) or len({g.lease_id for g in grants}) != len(
        requests
    ):
        raise RuntimeError("Missing or repeated wave lease")
    for request, grant in zip(requests, grants, strict=True):
        k = int(grant.backend_id)
        if (
            k not in (0, 1)
            or grant.backend_addr != endpoints[k]
            or grant.weight_version != 0
            or await registry.acquire(request) != grant
        ):
            raise RuntimeError("Invalid wave assignment")
        loads[k] += request.work_ms
    state = await registry.snapshot(**identity)
    if max(loads) != optimum or state["outstanding"] != len(requests):
        raise RuntimeError(f"Wave work {loads}, minimum peak {optimum}")

    async def run_turn(request, grant, budget):
        meta = await generate(
            http,
            grant.backend_addr,
            f"Find 17 times 23. Request {request.session_id}",
            budget,
        )
        await registry.release(
            Release(**identity, lease_id=grant.lease_id, outcome="completed")
        )
        await registry.close_session(
            CloseSession(**identity, session_id=request.session_id)
        )
        return {
            "lease": grant.lease_id,
            "backend": grant.backend_id,
            "tokens": meta["completion_tokens"],
        }

    async with asyncio.TaskGroup() as tasks:
        turns = [
            tasks.create_task(run_turn(*row))
            for row in zip(requests, grants, budgets, strict=True)
        ]
    if (await registry.snapshot(**identity))["outstanding"]:
        raise RuntimeError("Wave did not drain")
    return {
        "loads_ms": loads,
        "minimum_peak_ms": optimum,
        "capacity": 2,
        "turns": [t.result() for t in turns],
    }


async def live_migration(http, registry, identity, client, endpoints, busy):
    """Two real agent histories initially share one replica. Replay both histories."""
    from areal.v2.inference_service.router.backend import Acquire

    sessions = [uuid4().hex for _ in range(2)]
    histories = {
        sid: f"Calculate {17 + i} times 23. Explain. Session {sid}."
        for i, sid in enumerate(sessions)
    }
    events = []

    async def stage(budgets, cold, budget):
        requests = [
            Acquire(
                **identity,
                session_id=sid,
                request_id=uuid4().hex,
                work_ms=n * 10,
                prefill_ms={"0": cost, "1": cost},
            )
            for sid, n, cost in zip(sessions, budgets, cold, strict=True)
        ]
        owners = {}

        async def send(r, g):
            sid = r.session_id
            i = sessions.index(sid)
            k = int(g.backend_id)
            if (
                sid in owners
                or k not in (0, 1)
                or g.backend_addr != endpoints[k]
                or g.weight_version != 0
            ):
                raise RuntimeError("Invalid live turn")
            owners[sid] = k
            meta = await generate(
                http, endpoints[k], histories[sid], budgets[i], audit=True
            )
            histories[sid] += (
                "\n" + meta["excerpt"] + f"\nTool result: {(17 + i) * 23}. Continue."
            )
            events.append(
                dict(
                    lease=g.lease_id,
                    backend=k,
                    turn=r.request_id,
                    tokens=meta["completion_tokens"],
                    cached_tokens=meta.get("cached_tokens"),
                    token_logprobs=[row[:2] for row in meta["output_token_logprobs"]],
                )
            )
            return r.request_id, "completed", None

        values = await client.execute_wave(http, requests, budget, send)
        if (
            values != [(r.request_id, 0) for r in requests]
            or (await registry.snapshot(**identity))["outstanding"]
        ):
            raise RuntimeError("Batch response or accounting mismatch")
        return [owners[sid] for sid in sessions]

    await registry.update_health(**identity, backend_id=str(1 - busy), healthy=False)
    if await stage([16, 16], [0, 0], 0) != [busy, busy]:
        raise RuntimeError("Could not seed cache owners")
    await registry.update_health(**identity, backend_id=str(1 - busy), healthy=True)
    await asyncio.sleep(0.02)
    costs = [90, 170] if os.environ["BENCH_WORKLOAD"] == "dev" else [260, 40]
    sizes = [36, 44] if os.environ["BENCH_WORKLOAD"] == "dev" else [52, 38]

    def objective(owners):
        work = [0, 0]
        extra = moves = 0
        for i, k in enumerate(owners):
            charge = costs[i] if k != busy else 0
            work[k] += 10 * sizes[i] + charge
            extra += charge
            moves += int(k != busy)
        return max(work), extra, moves

    optimum = min(
        objective(row) for row in [[busy, busy], [1 - busy, busy], [busy, 1 - busy]]
    )
    chosen = await stage(sizes, costs, 1)
    if objective(chosen) != optimum or optimum[0] >= objective([busy, busy])[0]:
        raise RuntimeError("Returning batch did not reduce peak optimally")
    if (
        await stage([16, 16], costs, 0) != chosen
        or len({e["lease"] for e in events}) != 6
    ):
        raise RuntimeError("Lost migrated ownership or repeated a lease")
    for sid in sessions:
        await client.close_session(http, sid)
    return dict(
        optimum=optimum,
        sticky_peak=objective([busy, busy])[0],
        owners=chosen,
        events=events,
    )


async def planned_group(http, registry, identity, client, endpoints, busy):
    """Execute two complete lanes around a synchronized external tool batch."""
    from areal.v2.inference_service.router.backend import Acquire, Release
    from areal.v2.inference_service.router.horizon import plan

    held = os.environ["BENCH_WORKLOAD"] == "held-out"
    work = [10, 10, 6] if held else [12, 12]
    ids = [uuid4().hex for _ in work]
    if busy:
        work.reverse()
    start = [0, 0]
    if not held:
        start[busy] = 12
    first = dict(
        v=0,
        width=12 if held else 18,
        busy=start,
        pending=0,
        consume=False,
        arrivals={s: [2, False] for s in ids},
    )
    last = dict(
        v=0,
        width=16 if held else 12,
        busy=[0, 0],
        pending=0,
        consume=True,
        arrivals={s: [w, True] for s, w in zip(ids, work, strict=True)},
    )
    group = uuid4().hex
    state = dict(
        rate=[1, 1],
        memory=[2, 2],
        cache=[[], []],
        version=0,
        budget=1,
        batch=len(ids),
        lag=0,
        issued=0,
        history=[],
        agents={s: [group, None, 1, [4, 4]] for s in ids},
        paths=[[1, [first, last]]],
    )
    prompts = {
        s: f"Agent {s}. "
        + ("Use the tool value to check your final answer. " * 12)
        + f"Calculate {13 + i} times 17."
        for i, s in enumerate(ids)
    }
    events = []
    placements = {}
    for step, stage in enumerate((first, last)):
        lanes = plan(json.loads(json.dumps(state)))
        if (
            not isinstance(lanes, list)
            or len(lanes) != 2
            or any(not isinstance(lane, list) for lane in lanes)
        ):
            raise RuntimeError("Invalid plan")
        ordered = [s for lane in lanes for s in lane]
        if sorted(ordered) != sorted(ids):
            raise RuntimeError("The complete group is feasible and must run")
        destinations = [str(k) for k, lane in enumerate(lanes) for _ in lane]
        requests = [
            Acquire(
                **identity,
                session_id=s,
                request_id=uuid4().hex,
                work_ms=stage["arrivals"][s][0],
                prefill_ms={"0": 4, "1": 4},
            )
            for s in ordered
        ]
        grants = await registry.acquire_planned(
            [r.model_copy(deep=True) for r in requests], destinations.copy()
        )
        assigned = {}
        for s, r, g, k in zip(ordered, requests, grants, destinations, strict=True):
            if (
                g.backend_id != k
                or g.backend_addr != endpoints[int(k)]
                or g.weight_version != 0
                or g != await registry.acquire(r)
            ):
                raise RuntimeError("Incorrect planned lease")
            if step and placements[s] != k:
                raise RuntimeError("A plan with zero additional migration cost exists")
            placements[s] = k
            assigned[s] = g
        # Completing every member needs all first turns now. In the final
        # phase the minimum possible maximum is 12 or 16, attained with no moves.
        for k, lane in enumerate(lanes):
            ticks = stage["busy"][k] + sum(
                stage["arrivals"][s][0] + (0 if step else 4) for s in lane
            )
            if ticks > stage["width"]:
                raise RuntimeError("Missed the group deadline")

        async def issue(k, lane):
            for s in lane:
                g = assigned[s]
                meta = await generate(
                    http,
                    endpoints[k],
                    prompts[s],
                    stage["arrivals"][s][0] * 4,
                    audit=True,
                )
                await registry.release(
                    Release(**identity, lease_id=g.lease_id, outcome="completed")
                )
                prompts[s] += (
                    "\n"
                    + meta["excerpt"]
                    + f"\nTool result: {(13 + ids.index(s)) * 17}. Finish."
                )
                events.append(
                    dict(
                        stage=step,
                        backend=k,
                        session=s,
                        lease=g.lease_id,
                        tokens=meta["completion_tokens"],
                        cached=meta.get("cached_tokens"),
                    )
                )

        await asyncio.gather(*(issue(k, lane) for k, lane in enumerate(lanes)))
        if (await registry.snapshot(**identity))["outstanding"]:
            raise RuntimeError("Planned group left outstanding work")
        if not step:
            await asyncio.sleep(0.03)
            state.update(
                paths=[[1, [last]]],
                cache=lanes,
                issued=len(ids),
                history=[[s, uuid4().hex, True, [0] * 8] for s in ids],
            )
            for s, k in placements.items():
                state["agents"][s][1] = int(k)
    if len({e["lease"] for e in events}) != 2 * len(ids):
        raise RuntimeError("Repeated generation")
    for s in ids:
        await client.close_session(http, s)
    return dict(events=events, groups=1, deadline=first["width"] + last["width"])


async def busy_replica_probe(http, registry, identity, client, endpoints, busy):
    idle = 1 - busy
    long_tokens = 896 if os.getenv("BENCH_WORKLOAD") == "held-out" else 1024
    probe_id = uuid4().hex
    observed = []

    async def issue(session, target, tokens):
        async def send(lease):
            url = endpoints[target]
            if lease.backend_addr != url or lease.backend_id != str(target):
                raise RuntimeError(
                    f"Expected generation on replica {target}, got {lease.backend_id}"
                )
            meta = await generate(
                http, url, f"Calculate 12 + 37. Request {session}", tokens
            )
            observed.append(
                {
                    "session": session,
                    "backend": target,
                    "lease": lease.lease_id,
                    "version": lease.weight_version,
                    "tokens": meta["completion_tokens"],
                    "finished": time.monotonic(),
                }
            )
            return meta["completion_tokens"], "completed"

        if await client.execute(http, session, send) != (tokens, 0):
            raise RuntimeError("Unexpected generation result")

    await registry.update_health(**identity, backend_id=str(idle), healthy=False)
    async with asyncio.TaskGroup() as tasks:
        long_requests = [
            tasks.create_task(issue(uuid4().hex, busy, long_tokens)) for _ in range(2)
        ]
        await wait_for_busy(http, endpoints[busy], 2, long_requests)
        await registry.update_health(**identity, backend_id=str(idle), healthy=True)
        # Only this fresh session can occupy the second server. Its actual decoded
        # token must arrive while both original requests still run on the first.
        await issue(probe_id, idle, 1)
        await wait_for_busy(http, endpoints[busy], 2, long_requests)
    await issue(probe_id, idle, 8)
    state = await registry.snapshot(**identity)
    if state["outstanding"] or len({e["lease"] for e in observed}) != 4:
        raise RuntimeError("Replay did not complete four distinct leases")
    exact = await exact_wave(http, registry, identity, endpoints, busy)
    return {
        "planned_group": await planned_group(
            http, registry, identity, client, endpoints, busy
        ),
        "exact_wave": exact,
        "migration": await live_migration(
            http, registry, identity, client, endpoints, busy
        ),
        "busy_replica": busy,
        "probe_session": probe_id,
        "events": observed,
    }


async def wave(args, output):
    from areal.v2.inference_service.router.backend import RegisterBackends, SetPoolState
    from areal.v2.inference_service.router.client import RouteClient

    identity = {"run_id": uuid4().hex, "pool_id": "pilot"}
    timeout = aiohttp.ClientTimeout(total=120)
    async with (
        router_service() as (registry, key, address),
        aiohttp.ClientSession(timeout=timeout) as http,
    ):
        for url in args.backend:
            async with http.get(f"{url}/health") as response:
                response.raise_for_status()
            async with http.post(f"{url}/flush_cache") as response:
                response.raise_for_status()
        await registry.register(
            RegisterBackends(
                **identity,
                weight_version=0,
                backends=[
                    {"backend_id": str(i), "backend_addr": url, "capacity": 2}
                    for i, url in enumerate(args.backend)
                ],
            )
        )
        await registry.set_state(
            identity["pool_id"],
            SetPoolState(
                run_id=identity["run_id"],
                control_seq=0,
                state="READY",
                weight_version=0,
            ),
        )
        client = RouteClient(
            address,
            **identity,
            admin_api_key=key,
            metadata_timeout=4,
            control_timeout=15,
        )
        client.set_sender_state(False, 0)
        if args.profile == "probe":
            receipt = await busy_replica_probe(
                http, registry, identity, client, args.backend, args.busy
            )
            output.write_text(json.dumps(receipt, indent=2) + "\n")
            return
        result = await episode(
            args,
            registry,
            identity,
            client,
            http,
            generate,
            os.environ["BENCH_WORKLOAD"],
        )
        output.write_text(json.dumps(result) + "\n")


def stop(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_backend(
    gpu, model, port, log, *, capacity=2, extra_args=(), environment=None
):
    from importlib.metadata import version
    import torch

    if (
        version("sglang") == "0.5.10.post1"
        and torch.cuda.get_device_capability()[0] >= 10
    ):
        # This release defaults to FA3 on this architecture, which FA3 rejects.
        extra_args = (
            "--attention-backend",
            "triton",
            "--disable-piecewise-cuda-graph",
            *extra_args,
        )
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tp-size",
            "1",
            "--dtype",
            "bfloat16",
            "--max-running-requests",
            str(capacity),
            "--context-length",
            "2048",
            "--mem-fraction-static",
            "0.35",
            "--enable-metrics",
            "--disable-cuda-graph",
            *extra_args,
        ],
        env=dict(
            os.environ if environment is None else environment,
            CUDA_VISIBLE_DEVICES=gpu,
            SGLANG_GRPC_PORT=str(free_port()),
        ),
        stdout=log,
        stderr=subprocess.STDOUT,
    )


async def orchestrate(args):
    gpus = [id for id in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if id]
    if len(gpus) != 2 or len(set(gpus)) != 2:
        raise RuntimeError(f"Expected an isolated two-GPU allocation, got {gpus}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    processes, files, endpoints = [], [], []
    try:
        async with aiohttp.ClientSession() as http:
            for index, gpu in enumerate(gpus):
                port = free_port()
                log = (output / f"sglang-{index}.log").open("w")
                files.append(log)
                process = start_backend(gpu, args.model, port, log)
                processes.append(process)
                endpoints.append(f"http://127.0.0.1:{port}")
                await wait_for_backend(http, endpoints[-1], process)
            await asyncio.gather(
                *(
                    generate(http, endpoint, "Warm-up arithmetic question.", 64)
                    for endpoint in endpoints
                )
            )
        # Both standalone servers produced tokens before loading any submission code.
        (output / "backends-ready").touch()
        for busy in (0, 1):
            probe = await asyncio.create_subprocess_exec(
                sys.executable,
                str(Path(__file__).resolve()),
                "wave",
                "--profile",
                "probe",
                "--backend",
                *endpoints,
                "--busy",
                str(busy),
                "--output",
                str(output / f"busy-{busy}.json"),
                env=dict(
                    os.environ,
                    PYTHONPATH=os.pathsep.join(
                        filter(
                            None,
                            (str(args.source / "candidate"), os.getenv("PYTHONPATH")),
                        )
                    ),
                ),
            )
            if await probe.wait():
                raise RuntimeError(
                    f"Two-GPU routing check failed with replica {busy} occupied"
                )
        if args.probe_only:
            return
        async with aiohttp.ClientSession() as http:
            ticks = []
            for _ in range(3):
                start = time.monotonic()
                await asyncio.gather(
                    *(
                        generate(http, url, "Measure steady-state service.", 96)
                        for url in endpoints
                    )
                )
                ticks.append((time.monotonic() - start) / 96)
            tick = statistics.median(ticks)
        telemetry_file = output / "nvml-sm-util.jsonl"
        with (
            telemetry_file.open("w") as stdout,
            (output / "nvml-sm-util.log").open("w") as stderr,
        ):
            telemetry = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("gpm_sample.py"))],
                stdout=stdout,
                stderr=stderr,
            )
        processes.append(telemetry)
        results = {
            "dynamic": {"reference": [], "least": [], "candidate": []},
            "uniform": {"least": [], "candidate": []},
        }
        for profile, paired in results.items():
            for index in range(4 if profile == "dynamic" else 2):
                order = (
                    ("least", "candidate")
                    if index in (0, 3)
                    else ("candidate", "least")
                )
                if profile == "dynamic" and index == 0:
                    order = ("reference", *order)
                for scenario in order:
                    receipt = output / f"{profile}-{scenario}-{index}.json"
                    with (output / f"{profile}-{scenario}-{index}.log").open(
                        "w"
                    ) as log:
                        result = await asyncio.create_subprocess_exec(
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "wave",
                            "--backend",
                            *endpoints,
                            "--profile",
                            profile,
                            *(["--estimated"] if scenario == "candidate" else []),
                            "--index",
                            str(index),
                            "--tick",
                            str(tick),
                            "--output",
                            str(receipt),
                            env=dict(
                                os.environ,
                                PYTHONPATH=os.pathsep.join(
                                    filter(
                                        None,
                                        (
                                            str(args.source / scenario),
                                            os.getenv("PYTHONPATH"),
                                        ),
                                    )
                                ),
                            ),
                            stdout=log,
                            stderr=asyncio.subprocess.STDOUT,
                        )
                        if await result.wait():
                            raise RuntimeError(
                                f"Replay failed: {profile}/{scenario}/{index}; see {log.name}"
                            )
                    paired[scenario].append(json.loads(receipt.read_text()))
        stop(telemetry)
        sm_samples = [
            json.loads(line) for line in telemetry_file.read_text().splitlines()
        ]
        summary = aggregate(results, sm_samples)
        (output / "paired-replay.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    finally:
        for process in reversed(processes):
            with suppress(ProcessLookupError):
                stop(process)
        for file in files:
            file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run_parser = modes.add_parser("run")
    run_parser.add_argument("--source", type=Path, required=True)
    run_parser.add_argument("--model", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)

    run_parser.add_argument("--probe-only", action="store_true")
    wave_parser = modes.add_parser("wave")
    wave_parser.add_argument("--backend", nargs=2, required=True)
    wave_parser.add_argument(
        "--profile", choices=("dynamic", "uniform", "probe"), required=True
    )
    wave_parser.add_argument("--estimated", action="store_true")
    wave_parser.add_argument("--index", type=int, default=0)
    wave_parser.add_argument("--tick", type=float, default=0)
    wave_parser.add_argument("--busy", type=int, choices=(0, 1), default=0)
    wave_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(orchestrate(args) if args.mode == "run" else wave(args, args.output))
