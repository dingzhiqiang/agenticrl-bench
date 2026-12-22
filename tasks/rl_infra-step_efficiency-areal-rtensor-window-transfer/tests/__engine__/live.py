"""A separate rollout worker, actual loopback control and tmpfs payloads."""

import asyncio
import multiprocessing

import aiohttp
import torch
from aiohttp import web
from fixtures import Error, match, raises, rt, world


def batch():
    return {
        "patches": torch.arange(257 * 257, dtype=torch.float32).view(257, 257).T,
        "grid": torch.tensor([1, 257, 257], dtype=torch.int64),
        "state": torch.arange(8192, dtype=torch.bfloat16)[1::2],
    }


async def serve(pipe, token):
    rt.runtime = rt.RTensorTransport(capacity=131072, count=1)
    rt.runtime.token = token
    rows = batch()
    version = 0
    log = []
    paths = []

    async def handle(req):
        nonlocal version
        assert req.headers[rt.AUTH_HEADER] == token
        p = await req.json()
        mgr = rt.runtime.exports
        if req.path.endswith("/release"):
            assert mgr.release(p["lease"])
            log.append(("ack", p["lease"]))
            return web.json_response({"status": "ok"})
        ids = p["shard_ids"]
        assert p["mode"] == "shm" and ids == list(rows)
        versions = [str(version), "grid", "state"]
        if p["offset"] and p.get("versions") != versions:
            log.append(("stale",))
            return web.Response(status=409)
        offer = mgr.offer(list(rows.values()), "shm", p["offset"], p["capacity"])
        log.append(("sent", offer["lease"], offer["offset"], offer["length"]))
        paths.append(rt._shm_path(offer["lease"]))
        if p["offset"] == 0 and version == 1:
            # A writer replaces the first shard after the first snapshot.
            rows["patches"] = rows["patches"] + 500
            version = 2
        return web.json_response(dict(offer, ids=ids, versions=versions))

    app = web.Application()
    app.router.add_post("/data/rdma/{operation}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    pipe.send(f"127.0.0.1:{runner.addresses[0][1]}")
    try:
        while True:
            command = await asyncio.to_thread(pipe.recv)
            if command == "stop":
                break
            if command == "switch":
                version = 1
            pipe.send(
                (
                    log,
                    not rt.runtime.exports.live and not any(p.exists() for p in paths),
                )
            )
            log.clear()
    finally:
        await runner.cleanup()
        rt.runtime.shutdown()


def worker(pipe, token):
    asyncio.run(serve(pipe, token))


async def live_roundtrip():
    ctx = multiprocessing.get_context("spawn")
    with world(49151, 2) as sys:
        a, b = ctx.Pipe()
        child = ctx.Process(target=worker, args=(b, sys.token))
        child.start()
        b.close()

        def receive():
            assert a.poll(15), "rollout process did not respond"
            return a.recv()

        try:
            addr = await asyncio.to_thread(receive)
            table = batch()
            ids = ["patches", "grid", "patches", "state", "patches", "grid"]
            size = sum(x.nbytes for x in table.values())
            async with aiohttp.ClientSession() as session:
                got = await rt.fetch(session, addr, ids)
                match(got, [table[k] for k in ids])
                assert len({got[i].data_ptr() for i in (0, 2, 4)}) == 3
                a.send("switch")
                sent, clean = await asyncio.to_thread(receive)
                assert clean and len(sent) == 2 * ((size + 49150) // 49151)
                for i, offset in enumerate(range(0, size, 49151)):
                    req, ack = sent[2 * i : 2 * i + 2]
                    assert req[2:] == (offset, min(size - offset, 49151))
                    assert ack == ("ack", req[1])
                with raises(Error):
                    await rt.fetch(session, addr, ids)
                a.send("status")
                history, clean = await asyncio.to_thread(receive)
                assert clean and [x[0] for x in history] == ["sent", "ack", "stale"]
                # The caller can start a new coherent batch on the same session.
                table["patches"] = table["patches"] + 500
                match(await rt.fetch(session, addr, ids), [table[k] for k in ids])
                a.send("status")
                final, clean = await asyncio.to_thread(receive)
                assert clean and len(final) == len(sent)
            return dict(
                unique_bytes=size,
                output_bytes=sum(table[k].nbytes for k in ids),
                windows=len(sent) // 2,
            )
        finally:
            if child.is_alive():
                try:
                    a.send("stop")
                except OSError:
                    pass
            a.close()
            await asyncio.to_thread(child.join, 4)
            if child.is_alive():
                child.kill()
                child.join()
