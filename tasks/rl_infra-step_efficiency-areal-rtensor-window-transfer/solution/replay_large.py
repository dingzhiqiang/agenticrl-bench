"""Optional large synthetic CPU replay outside the score. Requires a 256 MiB tmpfs window."""

import asyncio
import json
import multiprocessing as mp
import secrets
import shutil
import sys
import time
from pathlib import Path

import aiohttp
import torch
from aiohttp import web

if len(sys.argv) != 2:
    raise SystemExit("Usage: python replay_large.py SUBMISSION")
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from areal.infra.rpc import rdma_tensor_batch as rt  # noqa: E402

M = 2**20
torch.set_num_threads(2)


def data(n, key):
    tile = (torch.arange(4096, dtype=torch.int32) * 31 + key).to(torch.int16)
    return tile.repeat(n * M // 8192).view(torch.bfloat16).view(-1, 4096)


def init(token):
    rt.runtime = rt.RTensorTransport(capacity=512 * M, count=1)
    rt.runtime.token = token


async def serve(pipe, token):
    init(token)
    table = [data(192, 11), data(128, 17)]
    trace = []
    versions = ["x", "y"]
    switch = False
    paths = []

    async def control(req):
        nonlocal switch
        assert req.headers[rt.AUTH_HEADER] == token
        body = await req.json()
        if req.path.endswith("/release"):
            assert rt.runtime.exports.release(body["lease"])
            trace.append("ack")
            return web.json_response({"status": "ok"})
        assert body["shard_ids"] == ["img", "state"]
        if body["offset"] and body.get("versions") != versions:
            trace.append("stale")
            return web.Response(status=409)
        o = rt.runtime.exports.offer(
            table, body["mode"], body["offset"], body["capacity"]
        )
        paths.append(rt._shm_path(o["lease"]))
        trace.append([o["offset"] // M, o["length"] // M])
        out = web.json_response(dict(o, ids=body["shard_ids"], versions=versions))
        if switch:
            switch = False
            versions[1] = "new"
            table[1] = data(128, 79)
        return out

    app = web.Application()
    app.router.add_post("/data/rdma/{action}", control)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    pipe.send(f"127.0.0.1:{runner.addresses[0][1]}")
    try:
        while True:
            cmd = await asyncio.to_thread(pipe.recv)
            if cmd == "stop":
                break
            switch = cmd == "replace"
            pipe.send(
                (
                    trace,
                    not rt.runtime.exports.live and not any(f.exists() for f in paths),
                )
            )
            trace.clear()
    finally:
        rt.runtime.shutdown()
        await runner.cleanup()


def worker(*args):
    asyncio.run(serve(*args))


async def main():
    if shutil.disk_usage("/dev/shm").free < 256 * M:
        raise SystemExit("Need at least 256 MiB free in /dev/shm")
    token = secrets.token_hex(16)
    init(token)
    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(child, token))
    proc.start()
    child.close()
    try:
        if not conn.poll(60):
            raise TimeoutError("Worker startup")
        addr = conn.recv()
        seq = ["img", "state", "img"]
        good = [[0, 256], "ack", [256, 64], "ack"]
        async with aiohttp.ClientSession() as s:
            for step in range(3):
                start = time.monotonic()
                try:
                    r = await rt.fetch(s, addr, seq)
                except rt.RTensorTransportUnavailableError:
                    assert step == 1
                else:
                    assert step != 1
                    assert len(r) == 3 and len({x.data_ptr() for x in r}) == 3
                    for x, n, k in zip(
                        r,
                        [192, 128, 192],
                        [11, 17 if step == 0 else 79, 11],
                        strict=True,
                    ):
                        assert x.dtype == torch.bfloat16 and torch.equal(
                            x.view(torch.int16), data(n, k).view(torch.int16)
                        )
                    del r
                conn.send("replace" if not step else "status")
                if not conn.poll(30):
                    raise TimeoutError("Missing worker transcript")
                trace, clean = conn.recv()
                assert (
                    trace == ([[0, 256], "ack", "stale"] if step == 1 else good)
                    and clean
                )
                print(
                    json.dumps(
                        {
                            "step": step,
                            "windows_MiB": trace,
                            "drained": clean,
                            "seconds_with_validation": round(
                                time.monotonic() - start, 3
                            ),
                        }
                    ),
                    flush=True,
                )
    finally:
        try:
            conn.send("stop")
        except OSError:
            pass
        conn.close()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        rt.runtime.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
