"""Producer tests use a plain byte oracle, independent of the submitted reader."""

import concurrent.futures
import threading
import zlib
from unittest.mock import patch

import torch
from fixtures import Buffer, Error, raises, raw, rt, world


def exported(desc):
    if not desc["length"]:
        return b""
    if desc["mode"] == "shm":
        path = rt._shm_path(desc["lease"])
        assert path.stat().st_mode & 0o777 == 0o600
        return path.read_bytes()
    assert desc["endpoint"] == "192.0.2.8:4123"
    return bytes(Buffer.regions[desc["address"]][: desc["length"]])


def window_layout():
    tensors = [
        torch.tensor(-5, dtype=torch.int16),
        torch.arange(30, dtype=torch.float32).view(5, 6).T,
        torch.empty((2, 0)),
        torch.arange(7, dtype=torch.bfloat16)[::2],
        torch.tensor([True, False]),
    ]
    expected = b"".join(map(raw, tensors))
    with world(38) as system:
        mgr = system.exports
        for mode in ("shm", "rdma"):
            for start, size in [(0, 5), (1, 25), (119, 10), (len(expected) - 1, 80)]:
                d = mgr.offer(tensors, mode, start, size)
                payload = expected[start : start + min(size, 19)]
                assert (
                    d["mode"] == mode
                    and d["offset"] == start
                    and d["length"] == len(payload)
                )
                assert d["specs"] == [[str(t.dtype), list(t.shape)] for t in tensors]
                assert exported(d) == payload and d["crc"] == zlib.crc32(payload)
                assert mgr.release(d["lease"])
            empty = mgr.offer([torch.empty(0)], mode, 0, 1)
            assert empty["length"] == 0 and mgr.release(empty["lease"])
            for off, cap in [(-1, 1), (0, False), (True, 1), (len(expected), 9)]:
                with raises(ValueError):
                    mgr.offer(tensors, mode, off, cap)
            with raises(Error):
                mgr.offer([torch.tensor([1j]).conj()], mode, 0, 3)


def bounded_pack():
    # A tiny window into a large, expanded vision view must not materialize
    # the entire projection. Count actual Torch allocations, not host RSS.
    from torch.utils._python_dispatch import TorchDispatchMode

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for x in out if isinstance(out, (list, tuple)) else [out]:
                if isinstance(x, torch.Tensor) and x.untyped_storage().nbytes() > 65536:
                    raise AssertionError("Oversized staging allocation")
            return out

    with world(4096) as s:
        tile = torch.arange(257, dtype=torch.int32)
        x = tile.expand(8192, -1)
        start = x.nbytes - 9021
        expect = (raw(tile) * 10)[-9021 : -9021 + 2048]
        with Watch():
            d = s.exports.offer([x], "shm", start, 65536)
        assert exported(d) == expect
        assert s.exports.release(d["lease"]) and not rt._shm_path(d["lease"]).exists()


def path_isolation():
    with world(64, 2) as s:
        mgr = s.exports
        items = [torch.arange(9, dtype=torch.uint8)]

        def offer(mode):
            return mgr.offer(items, mode, 0, 32)

        # A busy RPC must return while all leases are still held.
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for first, second in [("shm", "rdma"), ("rdma", "shm")]:
                active = [offer(first), offer(first)]
                try:
                    blocked = pool.submit(offer, first)
                    active.extend([offer(second), offer(second)])
                    with raises(rt.ExportBusy):
                        blocked.result(timeout=3)
                    with raises(rt.ExportBusy):
                        pool.submit(offer, second).result(timeout=3)
                    assert all(exported(d) == raw(items[0]) for d in active)
                finally:
                    for d in active:
                        mgr.release(d["lease"])
        assert not mgr.live


def rollback():
    with world(64, 1) as system:
        mgr = system.exports
        items = [torch.arange(9, dtype=torch.uint8)]
        for mode in ("shm", "rdma"):
            paths = []
            original = rt._shm_path

            def observe(lease):
                paths.append(original(lease))
                return paths[-1]

            with (
                patch.object(rt, "_shm_path", observe),
                patch.object(threading.Timer, "start", side_effect=OSError("no timer")),
            ):
                with raises(OSError):
                    mgr.offer(items, mode, 0, 32)
            assert not mgr.live and not any(p.exists() for p in paths)
            d = mgr.offer(items, mode, 0, 32)
            assert exported(d) == raw(items[0])
            mgr.release(d["lease"])
        Buffer.fail_start = True
        with raises(OSError):
            mgr.offer(items, "rdma", 0, 32)
        Buffer.fail_start = False
        d = mgr.offer(items, "rdma", 0, 32)
        assert mgr.release(d["lease"])


def expiry():
    with world(48, 1) as system:
        m = system.exports

        def issue():
            return m.offer([torch.arange(4, dtype=torch.uint8)], "rdma", 0, 6)

        first = issue()
        key = first["lease"]
        assert m.live[key].timer.interval == 3 * rt.TIMEOUT_S
        assert m.release(key, expired=True) and not m.release(key)
        assert first["address"] not in Buffer.regions
        second = issue()
        Buffer.fail_close = True
        try:
            with raises(OSError):
                m.release(second["lease"], expired=True)
        finally:
            Buffer.fail_close = False
        with raises(rt.ExportBusy):
            issue()
        d = m.offer([torch.arange(3)], "shm", 0, 4)
        assert m.release(d["lease"])
    with world(64, 2) as system:
        m = system.exports
        m.offer([torch.ones(1)], "rdma", 0, 4)
        b = m.offer([torch.ones(1)], "shm", 0, 4)
        Buffer.fail_close = True
        try:
            system.shutdown()
        except OSError:
            # Shutdown may report the adapter's close error after draining.
            pass
        finally:
            Buffer.fail_close = False
        assert not m.live and not rt._shm_path(b["lease"]).exists()


def release_race():
    with world(48, 1) as s, concurrent.futures.ThreadPoolExecutor(8) as pool:
        m = s.exports

        def issue():
            return m.offer([torch.tensor([1.0])], "shm", 0, 8)

        for race in (False, True):
            d = issue()
            lease = d["lease"]
            barrier = threading.Barrier(8, timeout=4)

            def release(i):
                barrier.wait()
                return m.release(lease, expired=race and i == 0)

            outcomes = list(pool.map(release, range(8)))
            # The timer can lose to the first ACK. Only the real ACKs must
            # agree on whether the lease expired. A late timer is a no-op.
            acks = outcomes[1:] if race else outcomes
            assert all(acks) or (race and not any(acks) and outcomes[0])
            assert not rt._shm_path(lease).exists()
            next_offer = issue()
            assert m.release(lease) == all(acks)
            assert not m.release("0" * 32)
            with raises(rt.ExportBusy):
                issue()
            assert m.release(next_offer["lease"])


def retirement():
    """Local RPCs must progress while a remote registration closes."""
    with world(96, 1) as system, concurrent.futures.ThreadPoolExecutor(3) as pool:
        mgr = system.exports
        x = torch.arange(3)
        remote = mgr.offer([x], "rdma", 0, 48)
        local = mgr.offer([x], "shm", 0, 48)
        slot = mgr.live[remote["lease"]].slot
        started, finish = threading.Event(), threading.Event()
        close = slot.close

        def hold():
            started.set()
            assert finish.wait(8)
            close()

        with patch.object(slot, "close", hold):
            release = pool.submit(mgr.release, remote["lease"], expired=True)
            try:
                assert started.wait(3)
                assert pool.submit(mgr.release, local["lease"]).result(3)
                fresh = pool.submit(mgr.offer, [x], "shm", 0, 32).result(3)
                assert exported(fresh) == raw(x)
                assert pool.submit(mgr.release, fresh["lease"]).result(3)
            finally:
                finish.set()
                release.result(3)
