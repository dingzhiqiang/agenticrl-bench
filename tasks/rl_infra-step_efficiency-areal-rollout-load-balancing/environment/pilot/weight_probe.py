"""Hold a real sender's first lease across the first Megatron weight update."""

import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from areal.api.io_struct import ModelRequest
from areal.api.workflow_api import RolloutWorkflow
from areal.v2.inference_service.router.client import backend_session


def wait_for_file(path, seconds=90):
    deadline = time.monotonic() + seconds
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {path.name}")
        time.sleep(0.025)


class WeightProbeWorkflow(RolloutWorkflow):
    async def arun_episode(self, engine, data):
        from areal.api.cli_args import GenerationHyperparameters

        async with backend_session(engine, data["session"], close=False):
            prefix = await engine.agenerate(
                ModelRequest(
                    input_ids=data["prompt"],
                    gconfig=GenerationHyperparameters(n_samples=1, max_new_tokens=4),
                )
            )
            req = ModelRequest(
                input_ids=list(data["prompt"]) + list(prefix.output_tokens),
                gconfig=GenerationHyperparameters(n_samples=1, max_new_tokens=4),
            )
            response = await engine.agenerate(req)
        path = Path(data["output"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "prefix_tokens": prefix.output_tokens,
                    "prefix_versions": prefix.output_versions,
                    "tokens": response.output_tokens,
                    "versions": response.output_versions,
                }
            )
        )
        temporary.replace(path)
        return None


def install_probe(trainer, output, tokenizer):
    rollout = trainer.rollout
    pause = rollout.pause
    resume = rollout.resume
    result = output / "probe-result.json"

    def pause_after_probe():
        rollout.pause = pause
        worker, rank = rollout._choose_worker()
        rollout.scheduler.call_engine(
            worker_id=worker.id,
            engine_name=rollout._engine_name(rank),
            method="submit",
            workflow="weight_probe.WeightProbeWorkflow",
            workflow_kwargs={},
            task_id=-(os.getpid() + 1),
            group_size=1,
            data={
                "session": os.environ["BENCH_PROBE_SESSION"],
                "prompt": tokenizer.encode("Calculate 628 plus 41."),
                "output": str(result),
            },
        )
        wait_for_file(output / "probe-held")
        pause()
        (output / "sender-paused").touch()

        def resume_and_wait():
            rollout.resume = resume
            resume()
            wait_for_file(result)

        rollout.resume = resume_and_wait

    rollout.pause = pause_after_probe


class ProbeRelay:
    """Relay the probe's generation to the actual address selected by the Router."""

    def __init__(self, output):
        self.output = output
        self.session = os.environ["BENCH_PROBE_SESSION"]
        self.listeners = {}
        self.first_lease = None
        self.lock = asyncio.Lock()

    async def close(self):
        for runner, _ in self.listeners.values():
            await runner.cleanup()
        self.listeners.clear()

    async def origin(self, lease):
        # BackendSpec only accepts HTTP(S) origins. Separate loopback ports
        # distinguish a late send on the old lease from a send on the new one.
        lease_id = lease["lease_id"]
        async with self.lock:
            if lease_id not in self.listeners:

                async def generate(request):
                    return await self.generate(lease, request)

                app = web.Application()
                app.router.add_post("/generate", generate)
                runner = web.AppRunner(app)
                await runner.setup()
                try:
                    await web.TCPSite(runner, "127.0.0.1", 0).start()
                    port = runner.addresses[0][1]
                except BaseException:
                    await runner.cleanup()
                    raise
                self.listeners[lease_id] = (runner, f"http://127.0.0.1:{port}")
            return self.listeners[lease_id][1]

    async def lease(self, req, response):
        if req.get("session_id") != self.session:
            return response
        origin = await self.origin(response)
        if self.first_lease is None:
            self.first_lease = response["lease_id"]
        if response["weight_version"] == 0 and response["lease_id"] != self.first_lease:
            (self.output / "probe-held").touch()
            await asyncio.to_thread(wait_for_file, self.output / "sender-paused")
        return dict(response, backend_addr=origin)

    async def generate(self, lease, request):
        lease_id = lease["lease_id"]
        entry = dict(
            lease=lease_id, version=lease["weight_version"], backend=lease["backend_id"]
        )
        # Record attempts before forwarding, including ones that error on SGLang.
        with (self.output / "probe-generations.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        async with aiohttp.ClientSession() as http:
            async with http.post(
                lease["backend_addr"].rstrip("/") + "/generate",
                json=await request.json(),
            ) as reply:
                return web.Response(
                    body=await reply.read(),
                    status=reply.status,
                    content_type="application/json",
                )
