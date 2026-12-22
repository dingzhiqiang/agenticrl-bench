"""Sanity check on a small local batch over the public control protocol."""

import asyncio
import secrets

import aiohttp
from aiohttp import web
import torch

from areal.infra.rpc import rdma_tensor_batch as rt


async def main():
    rt.runtime = rt.RTensorTransport(capacity=128, count=2)
    rt.runtime.token = secrets.token_hex(16)
    source = {"image": torch.arange(12, dtype=torch.float32).reshape(3, 4)}

    async def control(request):
        assert request.headers[rt.AUTH_HEADER] == rt.job_token()
        body = await request.json()
        if request.path.endswith("release"):
            assert rt.runtime.exports.release(body["lease"])
            return web.json_response({"status": "ok"})
        ids = body["shard_ids"]
        offer = rt.runtime.exports.offer(
            [source[i] for i in ids], body["mode"], body["offset"], body["capacity"]
        )
        return web.json_response(dict(offer, versions=["v1"] * len(ids), ids=ids))

    app = web.Application()
    app.router.add_post("/data/rdma/{op}", control)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        addr = "127.0.0.1:" + str(runner.addresses[0][1])
        async with aiohttp.ClientSession() as session:
            (image,) = await rt.fetch(session, addr, ["image"])
            torch.testing.assert_close(image, source["image"], rtol=0, atol=0)
            assert not rt.runtime.exports.live
    finally:
        await runner.cleanup()
        rt.runtime.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
    print("Small local batch passed.")
