"""Start the pilot's two SGLang replicas outside the actor worker processes."""

import asyncio
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import aiohttp
import torch_memory_saver
from live_replay import free_port, start_backend, stop, wait_for_backend

from areal.api.io_struct import LocalInfServerInfo


async def wait_until_ready(port, process):
    async with aiohttp.ClientSession() as http:
        await wait_for_backend(http, f"http://127.0.0.1:{port}", process)


@contextmanager
def training_replicas(config, output):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 2 or len(set(devices)) != 2:
        raise RuntimeError(f"Expected two assigned GPUs: {devices}")
    site = Path(torch_memory_saver.__file__).resolve().parent.parent
    runtime = site / "nvidia/cu13/lib"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(runtime), env.get("LD_LIBRARY_PATH")))
    )
    env["PYTHONPATH"] = os.environ["PILOT_REPLAY_PYTHONPATH"]
    infos = []
    with ExitStack() as cleanup:
        for index, gpu in enumerate(devices):
            port = free_port()
            log = cleanup.enter_context((output / f"sglang-{index}.log").open("w"))
            process = start_backend(
                gpu,
                config.actor.path,
                port,
                log,
                capacity=config.sglang.max_running_requests,
                extra_args=("--enable-memory-saver",),
                environment=env,
            )
            cleanup.callback(stop, process)
            asyncio.run(wait_until_ready(port, process))
            infos.append(LocalInfServerInfo("127.0.0.1", port, process=None))
        yield infos
