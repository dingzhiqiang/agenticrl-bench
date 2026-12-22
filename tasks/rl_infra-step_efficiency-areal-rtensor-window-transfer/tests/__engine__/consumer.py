"""Actor behavior with controlled worker replies. No producer code under test."""

import asyncio
import threading
from unittest.mock import patch

import torch
from fixtures import (
    LOCAL,
    OTHER,
    REMOTE,
    Buffer,
    Error,
    Reply,
    Wire,
    match,
    raises,
    raw,
    rt,
    settle,
    wait,
    world,
)


def sample():
    return {
        "a": torch.arange(4, dtype=torch.uint8),
        "b": torch.arange(9, dtype=torch.float32).reshape(3, 3).T,
    }


async def reconstruction():
    table = {
        "mask": torch.tensor([True, False]),
        "pixel": torch.arange(35, dtype=torch.bfloat16).reshape(5, 7).T,
        "id": torch.tensor(-42),
        "empty": torch.empty((0, 3)),
        "bits": torch.tensor([float("nan"), -0.0]),
    }
    ids = ["pixel", "mask", "pixel", "empty", "bits", "id", "mask"]
    with world(19), Wire({REMOTE: table}, limit=13) as wire:
        got = await rt.fetch(wire, REMOTE, ids)
        match(got, [table[s] for s in ids])
        got[0].zero_()
        match([got[2]], [table["pixel"]])
        assert wire.issued == wire.acks
        unique = list(dict.fromkeys(ids))
        total = sum(table[i].nbytes for i in unique)
        assert sum(n for _, _, n in Buffer.reads) == total
        assert [b["offset"] for _, b in wire.requests] == list(range(0, total, 13))
        assert all(b["shard_ids"] == unique for _, b in wire.requests)
        match(await rt.fetch(wire, REMOTE, ["empty", "empty"]), [table["empty"]] * 2)
        assert wire.issued == wire.acks
    with world(64), Wire({REMOTE: sample()}) as wire:
        wire.edit = lambda d: d.pop("versions")
        match(await rt.fetch(wire, REMOTE, ["a"]), [sample()["a"]])
        assert wire.issued == wire.acks


async def snapshots():
    # Every window has a valid CRC, including the replaced shard.
    for fault in (
        "replaced",
        "declined",
        "missing",
        "bad_count",
        "blank",
        "shape",
        "vanished",
    ):
        with world(64), Wire({REMOTE: sample()}, limit=9) as wire:

            async def before(peer, body):
                if body["offset"]:
                    assert body["versions"] == [peer + "@a", peer + "@b"]
                    if fault == "declined":
                        return Reply(409)
                    wire.shards[peer]["b"].add_(200)

            def edit(d):
                if d["offset"]:
                    if fault == "replaced":
                        d["versions"][0] = "replacement"
                    if fault == "shape":
                        d["specs"][1][1] = [9]
                    if fault == "vanished":
                        d.pop("versions")
                elif fault == "missing":
                    d.pop("versions")
                elif fault == "bad_count":
                    d["versions"].pop()
                elif fault == "blank":
                    d["versions"][1] = ""

            wire.before, wire.edit = before, edit
            with raises(Error):
                await rt.fetch(wire, REMOTE, ["a", "b"])
            first = fault in ("missing", "bad_count", "blank")
            assert len(wire.requests) == (1 if first else 2)
            assert len(Buffer.reads) == (0 if first else 1) and wire.issued == wire.acks


async def identity():
    fields = [
        ("ids", ["b", "a"]),
        ("offset", False),
        ("offset", 1),
        ("mode", "shm"),
        ("lease", "deadbeef"),
        ("lease", "G" * 32),
    ]
    for key, value in fields:
        with world(64), Wire({REMOTE: sample()}) as wire:
            wire.edit = lambda d: d.update({key: value})
            with raises(Error):
                await rt.fetch(wire, REMOTE, ["a", "b"])
            assert not wire.acks and not Buffer.reads
    for key, value in [
        ("endpoint", "192.0.2.9:4222"),
        ("endpoint", "192.0.2.8:0"),
        ("address", 2**64 - 2),
        ("address", True),
        ("crc", False),
        ("crc", 2**32),
        ("length", 0),
        ("length", 5),
        ("length", True),
        ("specs", [["torch.uint8", [True]]]),
        ("specs", [["torch.uint8", [-1]]]),
        ("specs", [["torch.uint8", [1] * 65]]),
        ("specs", [["torch.unknown", [4]]]),
    ]:
        with world(), Wire({REMOTE: sample()}) as wire:
            wire.edit = lambda d: d.update({key: value})
            with raises(Error):
                await rt.fetch(wire, REMOTE, ["a"])
            assert wire.issued == wire.acks and not Buffer.reads


async def output_budget():
    for ids in [["b"], ["a"] * 5]:
        with (
            world(),
            Wire({REMOTE: sample()}) as wire,
            patch.object(rt, "MAX_BATCH_BYTES", 16),
        ):
            with patch.object(
                torch,
                "empty",
                side_effect=AssertionError("allocation before budget check"),
            ):
                with raises(MemoryError):
                    await rt.fetch(wire, REMOTE, ids)
            assert (
                len(wire.issued) == 1 and wire.acks == wire.issued and not Buffer.reads
            )
    with (
        world(),
        Wire({REMOTE: sample()}) as wire,
        patch.object(rt, "MAX_BATCH_BYTES", 16),
    ):
        match(await rt.fetch(wire, REMOTE, ["a"] * 4), [sample()["a"]] * 4)
        assert len(Buffer.reads) == 1


async def retries():
    for status, busy, n in [(503, False, 1), (409, False, 1), (503, True, 3)]:
        with world(), Wire({REMOTE: sample()}) as wire:

            async def before(*_):
                return Reply(status, busy=busy)

            wire.before = before
            with raises(Error):
                await rt.fetch(wire, REMOTE, ["a"])
            assert len(wire.requests) == n and not wire.acks and not Buffer.reads
    for lost in (2, 8):
        with world() as runtime, Wire({REMOTE: sample()}, limit=3) as wire:

            async def two_busy(*_):
                if len(wire.requests) % 3:
                    return Reply(503, busy=True)

            wire.before = two_busy
            wire.lost = lost
            match(await rt.fetch(wire, REMOTE, ["a"]), [sample()["a"]])
            assert (
                len(wire.requests) == 6
                and len(wire.issued) == 2
                and len(Buffer.reads) == 2
            )
            assert wire.requests[:3] == [wire.requests[0]] * 3
            assert wire.requests[3:] == [wire.requests[3]] * 3
            assert wire.acks == [wire.issued[0]] * 3 + [wire.issued[1]] * (
                3 if lost > 2 else 1
            )
            assert runtime.stats().get("ack_lost_count", 0) == (2 if lost > 2 else 0)


async def uncertain_reads():
    for fault in ("before", "after", "timeout", "unexpected"):
        with world(), Wire({REMOTE: sample()}) as wire:

            def fail():
                if fault == "timeout":
                    raise TimeoutError("in flight")
                raise RuntimeError("native helper stopped")

            if fault == "before":
                Buffer.fail_start = True
            elif fault == "after":
                wire.edit = lambda d: d.update(crc=d["crc"] ^ 1)
            else:
                Buffer.hook = fail
            with raises(
                {
                    "before": OSError,
                    "after": Error,
                    "timeout": TimeoutError,
                    "unexpected": RuntimeError,
                }[fault]
            ):
                await rt.fetch(wire, REMOTE, ["a"])
            assert len(wire.issued) == 1 and len(Buffer.reads) == int(fault != "before")
            assert wire.acks == (wire.issued if fault in ("before", "after") else [])


async def arbitration():
    for busy in (False, True):
        with (
            world() as runtime,
            Wire({REMOTE: sample(), OTHER: sample(), LOCAL: sample()}, limit=3) as wire,
        ):
            runtime.admission["rdma"] = threading.BoundedSemaphore(1)
            entered, proceed = asyncio.Event(), asyncio.Event()

            async def hold(peer, body):
                if peer == REMOTE and len(wire.requests) == 1:
                    entered.set()
                    await wait(proceed)
                    if busy:
                        return Reply(503, busy=True)

            wire.before = hold
            a = asyncio.create_task(rt.fetch(wire, REMOTE, ["a"]))
            await wait(entered)
            doomed = asyncio.create_task(rt.fetch(wire, OTHER, ["b"]))
            await settle()
            b = asyncio.create_task(rt.fetch(wire, OTHER, ["a"]))
            await settle()
            doomed.cancel()
            with raises(asyncio.CancelledError):
                await doomed
            match(
                await asyncio.wait_for(rt.fetch(wire, LOCAL, ["a"]), 3), [sample()["a"]]
            )
            assert [k for k, _ in wire.requests if k != LOCAL] == [REMOTE]
            proceed.set()
            await asyncio.wait_for(asyncio.gather(a, b), 4)
            remote = [peer for peer, _ in wire.requests if peer != LOCAL]
            assert remote[:2] == [REMOTE, OTHER], (
                "queued worker starved by retry or next window"
            )
            assert wire.issued == wire.acks or sorted(wire.issued) == sorted(wire.acks)
            assert runtime.admission["rdma"].acquire(blocking=False)
            runtime.admission["rdma"].release()


async def cancelled_read():
    with (
        world() as runtime,
        Wire({REMOTE: sample(), OTHER: sample(), LOCAL: sample()}) as wire,
    ):
        runtime.admission["rdma"] = threading.BoundedSemaphore(1)
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        unblock = threading.Event()

        def hold():
            loop.call_soon_threadsafe(entered.set)
            assert unblock.wait(8)

        Buffer.hook = hold
        task = asyncio.create_task(rt.fetch(wire, REMOTE, ["a"]))
        try:
            await wait(entered)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=3)
            assert task in done and task.cancelled()
            assert not wire.acks
            blocked = asyncio.create_task(rt.fetch(wire, OTHER, ["a"]))
            await settle()
            match(
                await asyncio.wait_for(rt.fetch(wire, LOCAL, ["a"]), 3), [sample()["a"]]
            )
            assert OTHER not in [p for p, _ in wire.requests]
        finally:
            Buffer.hook = None
            unblock.set()
        match(await asyncio.wait_for(blocked, 3), [sample()["a"]])
        # The interrupted read has now definitively completed. An ACK
        # after completion and expiry without ACK are both safe.
        assert sorted(k for k, _ in wire.acks if k != REMOTE) == sorted([LOCAL, OTHER])
        assert wire.acks.count(wire.issued[0]) <= 1


async def fanout():
    left, right = sample(), sample()
    right["a"].add_(80)
    refs = [(REMOTE, "a"), (OTHER, "a"), (REMOTE, "b"), (OTHER, "a"), (REMOTE, "a")]
    for fault in ("none", "error", "cancel"):
        with world(64), Wire({REMOTE: left, OTHER: right}, limit=60) as wire:
            waiting = asyncio.Event()
            started = asyncio.Event()
            drained = asyncio.Event()

            async def meet(peer, body):
                if peer == REMOTE:
                    started.set()
                    await wait(waiting)
                    if fault == "error":
                        return Reply(409)
                    if fault == "cancel":
                        await asyncio.Event().wait()
                else:
                    waiting.set()
                    try:
                        if fault == "none":
                            await wait(started)
                        else:
                            await asyncio.Event().wait()
                    finally:
                        drained.set()

            wire.before = meet
            assert await rt.fetch_many(wire, []) == []
            batch = asyncio.create_task(rt.fetch_many(wire, refs))
            if fault == "cancel":
                await wait(waiting)
                await wait(started)
                batch.cancel()
            if fault == "none":
                result = await asyncio.wait_for(batch, 4)
                match(result, [left["a"], right["a"], left["b"], right["a"], left["a"]])
                result[1].zero_()
                assert raw(result[3]) == raw(right["a"])
                assert len(wire.requests) == len(Buffer.reads) == 2
            else:
                with raises(Error if fault == "error" else asyncio.CancelledError):
                    await asyncio.wait_for(batch, 4)
            assert drained.is_set(), "failed batch left an RPC behind"


async def executor_isolation():
    """A small RPC executor can be occupied by the registered read."""
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    with world(64, 1), Wire({LOCAL: sample(), REMOTE: sample()}, limit=64) as wire:
        began = asyncio.Event()
        stop = threading.Event()

        def native():
            loop.call_soon_threadsafe(began.set)
            assert stop.wait(7), "local progress depended on finishing a remote read"

        Buffer.hook = native
        task = asyncio.create_task(rt.fetch(wire, REMOTE, ["a"]))
        try:
            await wait(began)
            result = await asyncio.wait_for(rt.fetch(wire, LOCAL, ["b", "b"]), 3)
            match(result, [sample()["b"]] * 2)
            assert not stop.is_set() and len(wire.acks) == 1
        finally:
            stop.set()
            Buffer.hook = None
            await asyncio.wait_for(task, 3)


async def quarantine():
    """A failed native import can still receive DMA after its coroutine ends."""
    with world(64, 2), Wire({REMOTE: sample(), OTHER: sample()}) as wire:
        uncertain = set()
        read = Buffer.read
        close = Buffer.close
        posted = []

        def fail_once(slot, *args, **kwargs):
            assert slot not in uncertain, (
                "reused a destination with uncertain completion"
            )
            posted.append(slot)
            if len(posted) == 1:
                uncertain.add(slot)
                raise TimeoutError("in flight")
            return read(slot, *args, **kwargs)

        def retire(slot):
            if slot in uncertain:
                raise OSError("still in flight")
            return close(slot)

        with (
            patch.object(Buffer, "read", fail_once),
            patch.object(Buffer, "close", retire),
        ):
            with raises(TimeoutError):
                await rt.fetch(wire, REMOTE, ["a"])
            assert not wire.acks
            result = await asyncio.wait_for(rt.fetch(wire, OTHER, ["a"]), 3)
            match(result, [sample()["a"]])
            assert len(posted) == 2 and posted[0] is not posted[1]
            assert wire.acks == wire.issued[1:]
