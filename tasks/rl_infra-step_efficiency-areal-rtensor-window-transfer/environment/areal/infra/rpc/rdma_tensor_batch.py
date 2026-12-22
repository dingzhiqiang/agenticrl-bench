# SPDX-License-Identifier: Apache-2.0
"""AReaL RTensor transport subset for CPU rollout workers and training actors.

This starter has a small local transfer path. The service owns the shard
store and version numbers. See protocol.md for the interop requirements.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import hmac
import logging
import mmap
import os
import threading
import time
import uuid
import zlib
from collections import Counter, deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import cached_property, lru_cache
from ipaddress import ip_address
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

import aiohttp
import numpy as np
import torch
from areal.utils.network import gethostip, split_hostport

logger = logging.getLogger("RTensorTransport")
AUTH_HEADER = "X-AReaL-RTensor-Job"
MAX_SHARDS = 32
MAX_BATCH_BYTES = 16384 * 1024**2
HTTP_MAX_BYTES = 1024 * 1024**2
BUFFER_BYTES = 512 * 1024**2
BUFFER_COUNT = 2
TIMEOUT_S = 30

Mode = Literal["shm", "rdma"]


class WindowOffer(TypedDict, total=False):
    ids: list[str]
    versions: list[str]
    mode: Mode
    lease: str
    offset: int
    length: int
    specs: list[list[str | list[int]]]
    crc: int
    address: int
    endpoint: str


class ReadTimings(NamedTuple):
    native: float
    checksum: float
    copied: float


DTYPES = {
    str(dtype): dtype
    for dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
}


class RTensorTransportUnavailableError(Exception):
    """Use the original HTTP backend for this group."""


class ExportBusy(RTensorTransportUnavailableError):
    """Producer admission failed. No lease was issued."""


class ReadUncertain(Exception):
    """A native read may still be accessing the producer."""


@dataclass(frozen=True)
class WorkerSettings:
    """Read once per worker, after its job environment has been installed."""

    mode: Literal["http", "rdma"]
    device: str | None
    token_file: str | None


def enabled() -> bool:
    return runtime.settings.mode == "rdma"


def job_token() -> str:
    return runtime.token


def _token(path: str | None) -> str:
    if not path:
        raise RTensorTransportUnavailableError("Missing RTensor job token file")
    try:
        value = Path(path).read_text().strip()
    except (OSError, UnicodeError) as exc:
        raise RTensorTransportUnavailableError("Cannot read RTensor job token") from exc
    if not value or not value.isascii() or not value.isprintable():
        raise RTensorTransportUnavailableError("invalid job token")
    return value


def authorized(token: str) -> bool:
    try:
        return bool(
            enabled()
            and token
            and token.isascii()
            and hmac.compare_digest(token, job_token())
        )
    except RTensorTransportUnavailableError:
        return False


@lru_cache(maxsize=1)
def local_ip() -> str:
    try:
        return gethostip()
    except RuntimeError as exc:
        raise RTensorTransportUnavailableError("Cannot determine local IP") from exc


def _valid_lease(lease: object) -> bool:
    return (
        isinstance(lease, str)
        and len(lease) == 32
        and all(c in "0123456789abcdef" for c in lease)
    )


def _shm_path(lease: str) -> Path:
    if not _valid_lease(lease):
        raise RTensorTransportUnavailableError("Invalid SHM lease")
    # Only open this job's private, unguessable tmpfs file, never a peer-supplied path.
    name = hmac.new(job_token().encode(), lease.encode(), hashlib.sha256).hexdigest()
    return Path("/dev/shm") / f"areal-rtensor-{name}"


class RegisteredBuffer:
    """Native interface. Production uses a Mooncake helper. Tests supply a CPU adapter.

    start() creates or reuses a registration. A failed start posts no read.
    After start(), region supports the buffer protocol. read() writes into
    that region. A read error does not establish completion. close() retires
    a registration and may raise if retirement has not completed.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.region = self.endpoint = self.address = None

    def start(self) -> None:
        raise RTensorTransportUnavailableError("No native device")

    def read(self, endpoint: str, address: int, length: int) -> None:
        raise RTensorTransportUnavailableError("No native device")

    def close(self) -> None:
        pass


class SlotPool:
    """Bound both posted offers and native registrations per worker role."""

    def __init__(self, capacity: int, count: int) -> None:
        self.capacity = capacity
        self.free = [RegisteredBuffer(capacity) for _ in range(count)]
        self.slots = tuple(self.free)
        self.condition = threading.Condition()

    def take(self, *, wait: bool = True) -> RegisteredBuffer:
        with self.condition:
            if not wait and not self.free:
                raise ExportBusy("RDMA export busy")
            if wait and not self.condition.wait_for(
                lambda: self.free, timeout=TIMEOUT_S
            ):
                raise RTensorTransportUnavailableError("slot wait timeout")
            return self.free.pop()

    def put(self, slot: RegisteredBuffer) -> None:
        with self.condition:
            self.free.append(slot)
            self.condition.notify()

    @contextmanager
    def borrow(self) -> Iterator[RegisteredBuffer]:
        slot = self.take()
        try:
            yield slot
        finally:
            self.put(slot)


def _byte_slice(tensor: torch.Tensor, start: int, end: int) -> memoryview:
    # contiguous() on a large strided view would allocate a second full tensor.
    # Pack such views in bounded logical slices instead.
    if tensor.is_contiguous():
        flat = tensor.detach().reshape(-1)
        # A length-one strided view can be contiguous with stride != 1.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        array = flat.view(torch.uint8).numpy()
        return memoryview(array)[start:end]
    size = tensor.element_size()
    first, last = start // size, (end + size - 1) // size
    values = torch.take(tensor.detach(), torch.arange(first, last, device="cpu"))
    return memoryview(values.view(torch.uint8).numpy())[
        start % size : start % size + end - start
    ]


def _copy_window(
    region: mmap.mmap,
    tensors: list[torch.Tensor],
    offset: int,
    length: int,
    *,
    to_region: bool,
) -> None:
    cursor = 0
    for tensor in tensors:
        if offset >= tensor.nbytes:
            offset -= tensor.nbytes
            continue
        count = min(tensor.nbytes - offset, length - cursor)
        chunk = count if tensor.is_contiguous() else 1024**2
        for i in range(0, count, chunk):
            n = min(chunk, count - i)
            view = _byte_slice(tensor, offset + i, offset + i + n)
            with memoryview(region)[cursor : cursor + n] as block:
                dst, src = (block, view) if to_region else (view, block)
                # Large Python memoryview assignments hold the GIL while
                # copying. Use native byte arrays without converting dtype.
                if n >= 1024**2:
                    np.copyto(
                        np.frombuffer(dst, np.uint8), np.frombuffer(src, np.uint8)
                    )
                else:
                    dst[:] = src
            cursor += n
        if cursor == length:
            return
        offset = 0
    if cursor != length:
        raise RTensorTransportUnavailableError("Incomplete tensor window")


class ExportLease(NamedTuple):
    slot: RegisteredBuffer | None
    path: Path | None
    timer: threading.Timer
    mode: Mode


class RTensorExportManager:
    """Keep leases until ACK. An orphan's registration is destroyed before reuse."""

    def __init__(self, capacity: int, count: int) -> None:
        self.lock = threading.Lock()
        self.live: dict[str, ExportLease] = {}
        self.released: deque[str] = deque(maxlen=1024)
        # Split the fixed staging budget and never wait on a WSGI thread:
        # release requests share the same executor as resolve.
        self.rdma = SlotPool(capacity // 2, count)
        self.shm = threading.BoundedSemaphore(count)

    def offer(
        self, tensors: list[torch.Tensor], mode: Mode, offset: int, capacity: int
    ) -> WindowOffer:
        length = sum(t.nbytes for t in tensors)
        if (
            mode != "shm"
            or not length
            or offset
            or length > min(capacity, self.rdma.capacity)
        ):
            raise RTensorTransportUnavailableError("Only small local batches")
        lease = uuid.uuid4().hex
        path = _shm_path(lease)
        with path.open("xb") as out:
            for t in tensors:
                out.write(t.contiguous().view(torch.uint8).numpy().tobytes())
        timer = threading.Timer(TIMEOUT_S * 3, self.release, (lease,))
        timer.daemon = True
        with self.lock:
            self.live[lease] = ExportLease(None, path, timer, mode)
            timer.start()
        return WindowOffer(
            lease=lease,
            mode=mode,
            length=length,
            offset=offset,
            specs=[[str(t.dtype), list(t.shape)] for t in tensors],
            crc=zlib.crc32(path.read_bytes()),
        )

    def release(self, lease: str, *, expired: bool = False) -> bool:
        with self.lock:
            record = self.live.pop(lease, None)
        if record is None:
            return False
        record.timer.cancel()
        record.path.unlink(missing_ok=True)
        return True


class RTensorTransport:
    """Process-local native resources, admission limits and transfer counters."""

    def __init__(self, capacity: int = BUFFER_BYTES, count: int = BUFFER_COUNT) -> None:
        self.exports = RTensorExportManager(capacity, count)
        self.imports = SlotPool(capacity, count)
        self.admission = {
            name: threading.BoundedSemaphore(limit)
            for name, limit in (("rdma", 6), ("shm", 2), ("http", 2))
        }
        self._stats: Counter[str] = Counter()
        self._stats_lock = threading.Lock()

    @cached_property
    def settings(self) -> WorkerSettings:
        mode = os.environ.get("AREAL_RTENSOR_TRANSPORT", "http")
        if mode not in ("http", "rdma"):
            raise ValueError("AREAL_RTENSOR_TRANSPORT must be http or rdma")
        return WorkerSettings(
            mode,
            os.environ.get("AREAL_RTENSOR_RDMA_DEVICE"),
            os.environ.get("AREAL_RTENSOR_RDMA_TOKEN_FILE"),
        )

    @cached_property
    def token(self) -> str:
        return _token(self.settings.token_file)

    def shutdown(self) -> None:
        with self.exports.lock:
            leases = list(self.exports.live)
        for lease in leases:
            try:
                self.exports.release(lease, expired=True)
            except Exception:
                logger.exception("Failed to reclaim RTensor export")
        for slot in (*self.imports.slots, *self.exports.rdma.slots):
            try:
                slot.close()
            except Exception:
                logger.exception("Failed to close RTensor buffer")

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def record(self, mode: str, nbytes: int, *, reason: str = "") -> None:
        with self._stats_lock:
            self._stats[mode + "_bytes"] += nbytes
            self._stats[mode + "_count"] += 1
            if reason:
                self._stats["fallback_" + reason] += 1

    @asynccontextmanager
    async def inflight_limit(self, mode: str) -> AsyncIterator[None]:
        limit = self.admission[mode]
        while not limit.acquire(blocking=False):
            await asyncio.sleep(0.01)
        try:
            yield
        finally:
            limit.release()


runtime = RTensorTransport()
atexit.register(runtime.shutdown)


def _host_port(address: str) -> tuple[str, int]:
    try:
        return split_hostport(address)
    except ValueError as exc:
        raise RTensorTransportUnavailableError("Invalid peer address") from exc


def _mode(peer: str) -> Mode:
    if peer.lower() == "localhost":
        return "shm"
    try:
        if ip_address(peer).is_loopback:
            return "shm"
    except ValueError:
        pass
    return "shm" if peer == local_ip() else "rdma"


def _consume(offer: WindowOffer, tensors: list[torch.Tensor]) -> ReadTimings:
    length = offer["length"]
    if not length:
        return ReadTimings(0.0, 0.0, 0.0)

    def copy(region: mmap.mmap) -> tuple[float, float]:
        start = time.monotonic()
        if zlib.crc32(memoryview(region)[:length]) != offer["crc"]:
            raise RTensorTransportUnavailableError("Window checksum mismatch")
        checked = time.monotonic()
        _copy_window(region, tensors, offer["offset"], length, to_region=False)
        return checked - start, time.monotonic() - checked

    if offer["mode"] == "shm":
        fd = os.open(_shm_path(offer["lease"]), os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_size != length or info.st_uid != os.geteuid():
                raise RTensorTransportUnavailableError("Invalid SHM object")
            with mmap.mmap(fd, length, access=mmap.ACCESS_READ) as region:
                return ReadTimings(0.0, *copy(region))
        finally:
            os.close(fd)
    with runtime.imports.borrow() as slot:
        start = time.monotonic()
        slot.start()
        try:
            slot.read(offer["endpoint"], offer["address"], length)
        except Exception as exc:
            # Completion cannot be inferred from a broken helper connection.
            raise ReadUncertain("RDMA read completion unknown") from exc
        return ReadTimings(time.monotonic() - start, *copy(slot.region))


async def fetch(
    session: aiohttp.ClientSession, node_addr: str, ids: list[str]
) -> list[torch.Tensor]:
    peer, _ = _host_port(node_addr)
    mode = _mode(peer)
    base = f"http://{node_addr}/data/rdma"
    headers = {AUTH_HEADER: job_token()}
    body = dict(mode=mode, shard_ids=ids, offset=0, capacity=runtime.imports.capacity)
    async with runtime.inflight_limit(mode):
        async with session.post(
            base + "/resolve",
            json=body,
            headers=headers,
            timeout=TIMEOUT_S,
            allow_redirects=False,
        ) as resp:
            if resp.status != 200:
                raise RTensorTransportUnavailableError("Resolve failed")
            offer = await resp.json()
        result = [
            torch.empty(shape, dtype=DTYPES[name]) for name, shape in offer["specs"]
        ]
        await asyncio.to_thread(_consume, offer, result)
        async with session.post(
            base + "/release",
            json={"lease": offer["lease"]},
            headers=headers,
            timeout=TIMEOUT_S,
            allow_redirects=False,
        ):
            pass
        return result


async def fetch_many(
    session: aiohttp.ClientSession, refs: list[tuple[str, str]]
) -> list[torch.Tensor]:
    """Return one tensor for each (worker address, shard ID)."""
    return [(await fetch(session, addr, [sid]))[0] for addr, sid in refs]
