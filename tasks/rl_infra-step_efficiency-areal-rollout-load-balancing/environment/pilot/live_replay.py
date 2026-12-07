"""Paired two-GPU SGLang replay through the candidate's real Router and client."""

import argparse
import asyncio
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import uuid4

import aiohttp


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def wait_for_backend(session, url, process):
    async with asyncio.timeout(240):
        while process.poll() is None:
            try:
                async with session.get(f"{url}/health", timeout=4) as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"SGLang process exited during startup: rc={process.returncode}")


async def generate(http, url, text, tokens):
    async with http.post(
        f"{url}/generate",
        json={
            "text": text,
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
    return meta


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
    return {"busy_replica": busy, "probe_session": probe_id, "events": observed}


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
        turns = []

        async def turn(name, index, tokens, prompt):
            launch = time.monotonic()

            async def send(lease):
                got_lease = time.monotonic()
                meta = await generate(http, lease.backend_addr, prompt, tokens)
                turns.append(
                    {
                        "session": name,
                        "turn": index,
                        "backend": lease.backend_id,
                        "lease": lease.lease_id,
                        "version": lease.weight_version,
                        "router_seconds": got_lease - launch,
                        "elapsed_seconds": time.monotonic() - launch,
                        "prompt_tokens": meta.get("prompt_tokens"),
                        "tokens": meta["completion_tokens"],
                    }
                )
                return meta["completion_tokens"], "completed"

            value, version = await client.execute(http, name, send)
            if value != tokens or version != 0:
                raise RuntimeError(
                    f"Unexpected generation result for {name}: {(value, version)}"
                )

        async def short(number):
            name = f"short-{number}"
            start = time.monotonic()
            prompt = f"Question {number}: explain why {number} plus 7 has the result it does."
            await turn(name, 0, 48, prompt)
            await turn(name, 1, 48, prompt + " Now show a second method.")
            return time.monotonic() - start

        if args.profile == "skew":
            await registry.update_health(**identity, backend_id="1", healthy=False)
            prelude = [
                asyncio.create_task(
                    turn(
                        f"long-{i}",
                        0,
                        512,
                        f"Essay {i}: describe how a city grows over centuries.",
                    )
                )
                for i in range(2)
            ]
            await wait_for_busy(http, args.backend[0], 2, prelude)
            await registry.update_health(**identity, backend_id="1", healthy=True)
        else:
            prelude = []
        started = time.monotonic()
        sessions = 13 if os.getenv("BENCH_WORKLOAD") == "held-out" else 16
        durations = await asyncio.gather(*(short(i) for i in range(sessions)))
        short_finished = time.monotonic()
        if prelude:
            await asyncio.gather(*prelude)
        finished = time.monotonic()
        snapshot = await registry.snapshot(**identity)
        expected_turns = 2 * sessions + len(prelude)
        counts = Counter(entry["backend"] for entry in turns)
        by_session = {}
        for event in turns:
            by_session.setdefault(event["session"], set()).add(event["backend"])
        if (
            len(turns) != expected_turns
            or len({e["lease"] for e in turns}) != expected_turns
        ):
            raise RuntimeError("Unexpected generation or duplicate lease in the replay")
        if set(counts) != {"0", "1"} or any(
            len(owners) != 1 for owners in by_session.values()
        ):
            raise RuntimeError(
                f"Backend utilization or session ownership mismatch: {counts}"
            )
        if snapshot["outstanding"] != 0 or snapshot["state"] != "READY":
            raise RuntimeError(f"Pool did not drain: {snapshot}")
        output.write_text(
            json.dumps(
                {
                    "profile": args.profile,
                    "counts": dict(counts),
                    "snapshot": snapshot,
                    "turns": turns,
                    "short_seconds": durations,
                    "short_wave_started": started,
                    "short_wave_finished": short_finished,
                    "short_wall_seconds": short_finished - started,
                    "wave_wall_seconds": finished - started,
                },
                indent=2,
            )
            + "\n"
        )


def percentile(values, quantile):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(values) * quantile) - 1)]


def summarize(results, sm_samples):
    output = {}
    for profile, paired in results.items():
        metrics = {}
        for scenario, rows in paired.items():
            durations = [value for row in rows for value in row["short_seconds"]]
            events = [
                entry
                for row in rows
                for entry in row["turns"]
                if entry["session"].startswith("short-")
            ]
            metrics[scenario] = {
                "short_p95_s": percentile(durations, 0.95),
                "short_wave_median_s": statistics.median(
                    row["short_wall_seconds"] for row in rows
                ),
                "short_tokens_per_s": sum(entry["tokens"] for entry in events)
                / sum(row["short_wall_seconds"] for row in rows),
                "short_turns_by_backend": dict(
                    Counter(entry["backend"] for entry in events)
                ),
            }
            windows = [
                entry
                for row in rows
                for entry in sm_samples
                if row["short_wave_started"] <= entry["start"]
                and entry["end"] <= row["short_wave_finished"]
            ]
            if windows:
                means = [
                    statistics.mean(card)
                    for card in zip(
                        *(entry["sm_util_pct"] for entry in windows), strict=True
                    )
                ]
                metrics[scenario]["nvml_sm_util_pct_by_gpu"] = means
                metrics[scenario]["nvml_sm_util_gap_pct_points"] = abs(
                    means[0] - means[1]
                )
                metrics[scenario]["nvml_sm_util_windows"] = len(windows)
        metrics["p95_speedup"] = (
            metrics["reference"]["short_p95_s"] / metrics["candidate"]["short_p95_s"]
        )
        output[profile] = metrics
    return output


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
            profile: {"reference": [], "candidate": []}
            for profile in ("skew", "uniform")
        }
        for profile, paired in results.items():
            for index in range(args.pairs):
                order = (
                    ("reference", "candidate")
                    if index % 2 == 0
                    else ("candidate", "reference")
                )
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
        summary = summarize(results, sm_samples)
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
    run_parser.add_argument("--pairs", type=int, default=2)
    run_parser.add_argument("--probe-only", action="store_true")
    wave_parser = modes.add_parser("wave")
    wave_parser.add_argument("--backend", nargs=2, required=True)
    wave_parser.add_argument(
        "--profile", choices=("skew", "uniform", "probe"), required=True
    )
    wave_parser.add_argument("--busy", type=int, choices=(0, 1), default=0)
    wave_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(orchestrate(args) if args.mode == "run" else wave(args, args.output))
