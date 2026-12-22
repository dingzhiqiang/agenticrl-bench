"""Independent wire producer and controllable completion boundary."""

from __future__ import annotations

import asyncio
import copy
import os
import secrets
import uuid
import zlib
from contextlib import contextmanager
from unittest.mock import patch
from urllib.parse import urlsplit

import aiohttp
import torch
from areal.infra.rpc import rdma_tensor_batch as rt

REMOTE = "192.0.2.8:9200"
LOCAL = "127.0.0.1:9201"
OTHER = "192.0.2.9:9202"
Error = rt.RTensorTransportUnavailableError


def raw(t):
    return (
        t.detach()
        .contiguous()
        .reshape(-1)
        .clone(memory_format=torch.contiguous_format)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )


def match(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        assert a.device.type == "cpu" and a.shape == b.shape and a.dtype == b.dtype
        assert raw(a) == raw(b), "tensor bits changed"


@contextmanager
def raises(cls):
    try:
        yield
    except cls:
        return
    raise AssertionError(f"expected {cls.__name__}")


class Buffer:
    """The worker cannot use the native device in this offline benchmark."""

    regions = {}
    reads = []
    hook = None
    fail_start = False
    fail_close = False

    def __init__(self, capacity):
        self.capacity = capacity
        self.region = None
        self.address = None
        self.endpoint = None
        self.closes = 0

    def start(self):
        if Buffer.fail_start:
            raise OSError("registration failed")
        if self.region is None:
            self.region = bytearray(self.capacity)
            self.address = id(self.region)
            self.endpoint = "192.0.2.8:4123"
            Buffer.regions[self.address] = self.region

    def read(self, endpoint, address, length):
        Buffer.reads.append((endpoint, address, length))
        if Buffer.hook:
            Buffer.hook()
        self.region[:length] = Buffer.regions[address][:length]

    def close(self):
        self.closes += 1
        if Buffer.fail_close:
            raise OSError("deregistration incomplete")
        if self.region is not None:
            Buffer.regions.pop(self.address)
            self.region = None


@contextmanager
def world(capacity=32, count=2):
    Buffer.reads.clear()
    Buffer.regions.clear()
    Buffer.hook = None
    Buffer.fail_start = Buffer.fail_close = False
    with patch.object(rt, "RegisteredBuffer", Buffer):
        system = rt.RTensorTransport(capacity=capacity, count=count)
        system.token = secrets.token_hex(16)
        with patch.object(rt, "runtime", system):
            try:
                yield system
            finally:
                Buffer.hook = None
                Buffer.fail_start = Buffer.fail_close = False
                system.shutdown()


class Reply:
    def __init__(self, status, body=None, *, busy=False):
        self.status = status
        self.body = body
        self.headers = {"Retry-After": "0"} if busy else {}

    async def json(self, **kwargs):
        return copy.deepcopy(self.body)


class Request:
    def __init__(self, coroutine):
        self.coroutine = coroutine

    def __await__(self):
        return self.coroutine.__await__()

    async def __aenter__(self):
        return await self.coroutine

    async def __aexit__(self, *args):
        pass


class Wire:
    def __init__(self, shards, limit=11):
        self.shards = shards
        self.limit = limit
        self.acks = []
        self.requests = []
        self.issued = []
        self.before = None
        self.edit = None
        self.lost = 0
        self.paths = []

    def post(self, url, *, json, headers, allow_redirects=True, timeout=None, **kwargs):
        assert not allow_redirects and timeout is not None
        assert headers[rt.AUTH_HEADER] == rt.job_token()
        return Request(self.handle(urlsplit(str(url)), copy.deepcopy(json)))

    async def handle(self, url, body):
        if url.path == "/data/rdma/release":
            assert list(body) == ["lease"]
            self.acks.append((url.netloc, body["lease"]))
            if len(self.acks) <= self.lost:
                if len(self.acks) % 2:
                    raise aiohttp.ServerDisconnectedError()
                return Reply(503)
            return Reply(200, {"status": "ok"})
        assert url.path == "/data/rdma/resolve" and url.scheme == "http"
        peer = url.netloc
        self.requests.append((peer, copy.deepcopy(body)))
        if self.before:
            reply = await self.before(peer, body)
            if reply is not None:
                return reply
        ids = body["shard_ids"]
        assert len(set(ids)) == len(ids)
        assert body["capacity"] == rt.runtime.imports.capacity
        assert body["mode"] == ("shm" if peer == LOCAL else "rdma")
        offset = body["offset"]
        data = [self.shards[peer][sid] for sid in ids]
        versions = [peer + "@" + sid for sid in ids]
        if offset and body.get("versions") != versions:
            return Reply(409)
        payload = b"".join(raw(t) for t in data)[
            offset : offset + min(body["capacity"], self.limit)
        ]
        key = uuid.uuid4().hex
        offer = dict(
            mode=body["mode"],
            ids=ids,
            offset=offset,
            versions=versions,
            specs=[[str(t.dtype), list(t.shape)] for t in data],
            lease=key,
            length=len(payload),
            crc=zlib.crc32(payload),
        )
        if payload and peer == LOCAL:
            path = rt._shm_path(key)
            self.paths.append(path)
            with os.fdopen(
                os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as f:
                f.write(payload)
        elif peer != LOCAL:
            address = 100000 + len(self.issued) * 1000
            Buffer.regions[address] = payload
            offer.update(address=address, endpoint=url.hostname + ":4123")
        self.issued.append((peer, key))
        if self.edit:
            self.edit(offer)
        return Reply(200, offer)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for path in self.paths:
            path.unlink(missing_ok=True)


async def wait(event):
    await asyncio.wait_for(event.wait(), timeout=3)


async def settle():
    for _ in range(6):
        await asyncio.sleep(0)
