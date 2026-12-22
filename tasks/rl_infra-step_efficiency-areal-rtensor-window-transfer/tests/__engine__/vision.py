"""Gloo training ranks. Observe wire bytes and kernel mappings outside the submission."""

import asyncio
import gc
import json
import multiprocessing
import os
import pickle
import resource
import sys
import tempfile
from collections import defaultdict, namedtuple
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import aiohttp
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from fixtures import match, raw, rt, world

Turn = namedtuple("Turn", "grid frames")
KEY = "multi_modal_inputs"
NODES = ("a", "b", "a", "c")
BLOCK = 4096
MAX_MESSAGE = 65536


def gather(obj, group=None):
    result = [None] * dist.get_world_size(group)
    dist.all_gather_object(result, obj, group=group)
    return result


def file_location(t):
    ptr = t.data_ptr()
    for row in Path("/proc/self/maps").read_text().splitlines():
        region, mode, offset, device, inode, *path = row.split()
        low, high = (int(v, 16) for v in region.split("-"))
        if low <= ptr < high:
            assert mode.endswith("s") and int(inode) > 0 and "(deleted)" in path, (
                "not a shared, unlinked file"
            )
            return device, inode, int(offset, 16) + ptr - low
    raise AssertionError("Missing tensor mapping")


def mappings(root):
    gc.collect()
    return {
        row.split()[4]
        for row in Path("/proc/self/maps").read_text().splitlines()
        if str(root) in row
    }


class Tap:
    """Record public Gloo calls. Keep control metadata out of the payload count."""

    def __init__(self, src, group, damage):
        self.src = src
        self.group = group
        self.sent = []
        self.damage = damage
        self.receives = 0
        self.calls = 0

    def wrap(self, name):
        actual = getattr(dist, name)

        def op(tensor, *args, **kwargs):
            sending = name in ("send", "isend")
            if sending:
                dst = args[0] if args else kwargs["dst"]
                assert dist.get_rank() == self.src
                assert (
                    tensor.dtype == torch.uint8
                    and tensor.ndim == 1
                    and tensor.is_contiguous()
                )
                assert 0 < tensor.numel() <= MAX_MESSAGE
                assert NODES[dst] != NODES[self.src]
                self.sent.append((NODES[dst], raw(tensor)))
            result = actual(tensor, *args, **kwargs)
            if sending or not self.damage:
                return result
            self.receives += 1
            if self.receives != 2:
                return result
            if name == "recv":
                tensor[0] ^= 1
                return result

            class Completion:
                damaged = False

                def __getattr__(self, key):
                    return getattr(result, key)

                def wait(self, *a, **kw):
                    done = result.wait(*a, **kw)
                    if not self.damaged:
                        tensor[0] ^= 1
                        self.damaged = True
                    return done

            return Completion()

        return op


class Actor:
    def __init__(self, rank, root, private=False):
        self.rank = rank
        self.root = root
        self.directory = root / ("private" if private and rank == 2 else NODES[rank])
        from areal.infra.rpc.node_shared_vision import NodeSharedVisionTransport

        self.impl = NodeSharedVisionTransport(
            self.ordinary, node_name=NODES[rank], directory=str(self.directory)
        )
        self.history = []

    def ordinary(self, data, *, src_rank, group, preserve_tensor_aliases):
        assert self.tap.src == src_rank and self.tap.group is group
        assert preserve_tensor_aliases == self.aliases
        self.tap.calls += 1
        if self.rank == src_rank:
            if self.delegate:
                assert data is self.original
            if self.marker:
                assert self.marker not in pickle.dumps(data), (
                    "pixels in the ordinary broadcast"
                )
        objects = [data]
        dist.broadcast_object_list(objects, src=src_rank, group=group)
        return objects[0]

    def run(
        self,
        batch,
        src,
        expected,
        *,
        group=None,
        aliases=True,
        delegate=False,
        marker=None,
        error=None,
    ):
        self.original = batch if self.rank == src else None
        self.aliases = aliases
        self.marker = marker
        self.delegate = delegate
        tap = self.tap = Tap(src, group, error == "corrupt" and NODES[self.rank] == "b")
        before = mappings(self.root) if error else None
        with ExitStack() as scope:
            import areal.infra.rpc.node_shared_vision as vision

            hooks = {key: tap.wrap(key) for key in ("send", "recv", "isend", "irecv")}
            # Also cover normal module-level "from torch.distributed import send".
            for key, func in hooks.items():
                for symbol, value in list(vars(vision).items()):
                    if value is getattr(dist, key):
                        scope.enter_context(patch.object(vision, symbol, func))
            scope.enter_context(patch.multiple(dist, **hooks))
            try:
                result = self.impl(
                    self.original,
                    src_rank=src,
                    group=group,
                    preserve_tensor_aliases=aliases,
                )
            except RuntimeError:
                if not error:
                    raise
            else:
                assert not error, "one rank accepted a failed transaction"
                assert tap.calls == 1
        dist.barrier(group=group)
        if error:
            assert mappings(self.root) <= before, "failed mapping retained"
        # A follower can discover a private mount after its leader has
        # already started streaming. The group must still roll back.
        if self.rank == src and error not in ("private", "setup"):
            payloads = defaultdict(list)
            for node, data in tap.sent:
                payloads[node].append(data)
            assert set(payloads) == set(expected), "wrong destination nodes"
            for node, stream in expected.items():
                assert (
                    len(payloads[node])
                    == (len(stream) + MAX_MESSAGE - 1) // MAX_MESSAGE
                )
                assert b"".join(payloads[node]) == stream, (
                    "unexpected pixels or redundant bytes"
                )
        if not error:
            for directory in (self.directory, self.root / "private"):
                assert list(directory.iterdir()) == [directory / "keep"]
                assert (directory / "keep").read_text() == "untouched"
        self.history.append(sum(len(x) for x in expected.values()))
        if not error:
            return result


def fanout(src, payload, ranks=range(4)):
    return {NODES[r]: payload for r in ranks if NODES[r] != NODES[src]}


def pixels(n=50003):
    return torch.randn(n, generator=torch.Generator().manual_seed(447))


def containers(actor, group):
    x = pixels(601)
    src = 2
    grid = torch.arange(3)
    batch = {
        "tokens": torch.arange(29),
        KEY: Turn(
            grid,
            [
                x,
                {"again": x},
                x.clone(),
                torch.empty(0),
                torch.ones(3, requires_grad=True),
            ],
        ),
    }
    # Legacy delivery, then a nested batch with two equal independent storages.
    actor.run(batch, src, {}, aliases=False, delegate=True)
    got = actor.run(batch, src, fanout(src, raw(x) * 2), marker=raw(x)[:128])
    turn = got[KEY]
    assert isinstance(turn, Turn) and isinstance(turn.frames, list)
    a, b, c, empty, grad = turn.frames
    assert a is b["again"] and a.data_ptr() != c.data_ptr() and grad.requires_grad
    match(
        [a, c, empty, turn.grid, grad, got["tokens"]],
        [x, x, torch.empty(0), grid, torch.ones(3), batch["tokens"]],
    )
    actor.run({KEY: [grid]}, 1, {}, delegate=True)
    actor.run(batch, src, {})


def backing(actor, group):
    x = pixels()
    src = 3
    # Inspect files before unlink. The same file can be reached under different
    # path names by different ranks, so compare kernel file identities as well.
    files = []

    def audit(event, args):
        if event == "os.remove" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if path.parent == actor.directory and path.exists():
                st = path.stat()
                files.append((st.st_mode & 0o777, st.st_size))

    sys.addaudithook(audit)
    old = actor.run({KEY: x}, src, fanout(src, raw(x)))[KEY]
    for mode, size in files:
        assert mode == 0o600 and size <= x.nbytes + 4096
    locations = gather(file_location(old))
    assert locations[0] == locations[2]
    assert len({p[:2] for p in locations}) == 3
    if actor.rank == src:
        x.zero_()
    dist.barrier()
    match([old], [pixels()])
    for step in range(3):
        next_image = pixels() + step + 1
        new = actor.run({KEY: next_image}, src, fanout(src, raw(next_image)))[KEY]
        match([new, old], [next_image, pixels()])
    actor.impl.invalidate()
    del new
    actor.original = None
    assert mappings(actor.root) == {file_location(old)[1]}, (
        "cache or intermediate mapping leaked"
    )


def crops(actor, group):
    # Fail an accidental 7.2 GB logical clone before it can exhaust the host.
    virtual = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf(
        "SC_PAGE_SIZE"
    )
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = virtual + 1024**3
    if soft == resource.RLIM_INFINITY or soft > limit:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    base = pixels(25000).bfloat16()
    left = base[21:6021].reshape(120, 50).T
    right = base[8019:17990:3]
    middle = base[4801:8301]
    expanded = base[531:567].expand(100000000, 36)
    # Place a single element from the far end first in the traversal.
    tail = base[24703]
    items = [tail, left, right, middle, expanded, left]
    used = torch.zeros_like(base, dtype=torch.bool)
    used[21:8301] = True
    used[8019:17990:3] = True
    used[24703] = True
    wire = raw(base[used])
    got = actor.run({"turn": ({KEY: items},)}, 1, fanout(1, wire))["turn"][0][KEY]
    assert got[1] is got[-1]
    for t, ref in zip(got, items, strict=True):
        assert (
            t.dtype == ref.dtype and t.stride() == ref.stride() and t.shape == ref.shape
        )
        assert t.data_ptr() - got[0].data_ptr() == ref.data_ptr() - tail.data_ptr()
    match(got[:4] + [got[4][-1]], items[:4] + [expanded[-1]])
    # Read the unreferenced gap through the common storage, never the wire.
    span = got[1].as_strided((24703 - 21 + 1,), (1,), got[1].storage_offset())
    expected = base[21:24704].clone()
    expected[~used[21:24704]] = 0
    match([span], [expected])
    assert file_location(got[0])[:2] == file_location(got[2])[:2]
    # Change one hidden gap and one referenced byte in the sparse tail.
    base[20010] += 42
    actor.run({KEY: items}, 0, {})
    base[24703] += 8
    tail_block = raw(base[used])[(len(wire) - 1) // BLOCK * BLOCK :]
    after = actor.run({KEY: items}, 3, fanout(3, tail_block))[KEY]
    match([after[0]], [tail])


def delta(actor, group):
    a, b = pixels(34441), pixels(538)
    a[22] = -0.0
    a.view(torch.int32)[1700] = 0x7FC00001
    first = actor.run({KEY: [a, b]}, 1, fanout(1, raw(a) + raw(b)))[KEY]
    a[22] = 0.0
    a.view(torch.int32)[1700] = 0x7FC00002
    a[-1] += 9
    b[40] += 1
    wire = raw(a)[: 2 * BLOCK] + raw(a)[(a.nbytes // BLOCK) * BLOCK :] + raw(b)
    got = actor.run({KEY: [a, b]}, 0, fanout(0, wire))[KEY]
    match(got, [a, b])
    assert first[0].view(torch.int32)[1700] == 0x7FC00001
    # Same byte layout and contents despite different shapes, offsets and source.
    shifted = torch.cat([torch.zeros(3), a])[3:].view(1, -1).T
    got = actor.run({KEY: [shifted, b]}, 3, {})[KEY]
    match(got, [shifted, b])
    assert got[0].stride() == shifted.stride()
    # Equal wire length and payload but the positions no longer agree.
    holes = torch.zeros(2 * a.numel() - 1)
    holes[::2] = a
    actor.run({KEY: [holes[::2], b]}, 2, fanout(2, raw(a)))


def eviction(actor, group):
    a = pixels(19187)
    batch = {KEY: a}
    src = 1
    actor.run(batch, src, fanout(src, raw(a)))
    # Global rank 1 does not enter this overlapping, non-contiguous group.
    ranks = [0, 2, 3]
    if actor.rank in ranks:
        actor.run(batch, 3, fanout(3, raw(a), ranks), group=group)
    if actor.rank == 2:
        actor.impl.invalidate()
    actor.run(batch, src, {"a": raw(a)})
    if actor.rank in ranks:
        actor.run(batch, 2, {}, group=group)
    if actor.rank == 3:
        actor.impl.invalidate()
    actor.run(batch, 3, {})
    actor.run(batch, 2, {})
    if actor.rank == 0:
        actor.impl.invalidate(group)
    if actor.rank in ranks:
        actor.run(batch, 3, {"a": raw(a)}, group=group)
    actor.run(batch, 3, {})


def mount(actor, group):
    src = 3
    x = pixels(2103)
    y = pixels(3000)
    batch = {KEY: [x, y]}
    actor.run(batch, src, fanout(src, raw(x) + raw(y)))
    # A private mount can be empty or contain a same-sized unrelated file.
    # Mirror only size, on first open, regardless of which local rank leads.
    shadow = set()

    def wrong_file(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.parent not in [actor.root / "private", actor.root / "a"]:
            return
        other = (
            actor.root
            / ("a" if path.parent.name == "private" else "private")
            / path.name
        )
        if not path.exists() and other.is_file() and path not in shadow:
            shadow.add(path)
            with path.open("xb") as f:
                f.truncate(other.stat().st_size)

    for stale in [False, True]:
        isolated = Actor(actor.rank, actor.root, private=True)
        if stale:
            sys.addaudithook(wrong_file)
        isolated.run(batch, src, {}, error="private")
        dist.barrier()
        for path in shadow:
            path.unlink()
        dist.barrier()
        assert list(isolated.directory.iterdir()) == [isolated.directory / "keep"]

    # Fail setup on a remote node after we have a warm cache.
    directory = actor.root / "b"
    backup = actor.root / "saved"
    if actor.rank == 1:
        directory.rename(backup)
        directory.write_text("occupied")
    dist.barrier()
    actor.run({KEY: [x + 1, y + 1]}, src, {}, error="setup")
    if actor.rank == 1:
        assert directory.read_text() == "occupied"
        directory.unlink()
        backup.rename(directory)
    dist.barrier()
    actor.run(batch, src, {})
    actor.run({KEY: [x, y + 1]}, src, fanout(src, raw(y + 1)))


def corruption(actor, group):
    src = 0
    old = pixels()
    prior = actor.run({KEY: old}, src, fanout(src, raw(old)))[KEY]
    x = old + 1
    aux = pixels(16003).half()
    actor.run({KEY: [x, aux]}, src, fanout(src, raw(x) + raw(aux)), error="corrupt")
    match([prior], [old])
    actor.run({KEY: old}, src, {})
    match([actor.run({KEY: x}, src, fanout(src, raw(x)))[KEY]], [x])


async def collect_turn(session, address):
    """A local image fault must not stall the other rollout workers."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from fixtures import Wire

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    opening = asyncio.Event()
    proceed = threading.Event()
    stalled = threading.Event()
    expired = threading.Event()

    def delay(event, args):
        if event != "open" or stalled.is_set():
            return
        if not isinstance(args[0], (str, bytes)):
            return
        if not os.fsdecode(args[0]).startswith("/dev/shm/areal-rtensor-"):
            return
        stalled.set()
        loop.call_soon_threadsafe(opening.set)
        if not proceed.wait(7):
            expired.set()

    # The worker is already a separate process. Delay only the first
    # actor-side open. A native path that bypasses Python may finish early.
    sys.addaudithook(delay)
    workers = {
        f"192.0.2.{n + 1}:9300": {
            "view": torch.arange(79 + n * 137, dtype=torch.float32) + n
        }
        for n in range(15)
    }
    refs = [(peer, "view") for peer in workers] + [(next(iter(workers)), "view")]
    local = asyncio.create_task(
        rt.fetch(session, address, ["patches", "grid", "state", "patches"])
    )
    signal = asyncio.create_task(opening.wait())
    try:
        done, _ = await asyncio.wait(
            (signal, local), return_when=asyncio.FIRST_COMPLETED, timeout=5
        )
        assert done
        with Wire(workers, limit=4093) as wire:
            other = await asyncio.wait_for(rt.fetch_many(wire, refs), 4)
            assert not expired.is_set(), "local open blocked the other workers"
            match(other, [workers[peer][key] for peer, key in refs])
            assert sorted(wire.issued) == sorted(wire.acks)
    finally:
        proceed.set()
        signal.cancel()
        await asyncio.gather(signal, return_exceptions=True)
        images = await asyncio.wait_for(local, 4)
    return images, other


async def fetch_actual():
    import live

    # The independent rollout process owns its own live export manager.
    with world(49151, 2) as system:
        a, b = multiprocessing.Pipe()
        child = multiprocessing.get_context("fork").Process(
            target=live.worker, args=(b, system.token)
        )
        child.start()
        b.close()
        try:
            assert a.poll(10)
            address = a.recv()
            async with aiohttp.ClientSession() as session:
                images = await collect_turn(session, address)
            a.send("status")
            assert a.poll(10)
            log, clean = a.recv()
            assert clean and len(log) == 12
            return images
        finally:
            if child.is_alive():
                a.send("stop")
            child.join(3)
            if child.is_alive():
                child.kill()
                child.join()
            a.close()


def training(actor, group):
    import live

    src = 2
    table = live.batch()
    image, grid, state = table.values()
    if actor.rank == src:
        local, remote = actor.inputs
        image, grid, state, replay = local
        assert remote[0].data_ptr() != remote[-1].data_ptr()
        assert replay.data_ptr() != image.data_ptr()
    else:
        remote = [
            torch.arange(79 + n * 137, dtype=torch.float32) + n for n in range(15)
        ]
    # Collation identifies the same image in two turns and a later crop.
    batch = {
        "tokens": torch.arange(9),
        KEY: [
            Turn(grid, image),
            Turn(grid, image[3:80]),
            Turn(grid, state),
            Turn(grid, remote[:15]),
            Turn(grid, image),
        ],
    }
    stream = raw(table["patches"]) + raw(table["state"])
    stream += b"".join(raw(t) for t in remote[:15])
    values = actor.run(batch, src, fanout(src, stream))[KEY]
    assert values[0].frames is values[-1].frames
    match([values[i].frames for i in (0, 1, 2, 4)], [image, image[3:80], state, image])
    match(values[3].frames, remote[:15])
    match([values[0].grid], [grid])
    actor.run(batch, src, {})


def rank_main(rank, root, case):
    # Launch any rollout child before Gloo starts its background threads.
    inputs = asyncio.run(fetch_actual()) if case == "training" and rank == 2 else None
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=12),
    )
    try:
        group = (
            dist.new_group([0, 2, 3], backend="gloo", timeout=timedelta(seconds=12))
            if case == "eviction"
            else None
        )
        actor = Actor(rank, root)
        actor.inputs = inputs
        globals()[case](actor, group)
        dist.barrier()
        if rank == 0:
            (root / "metrics").write_text(json.dumps(actor.history))
    finally:
        dist.destroy_process_group()


def exercise(case):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root = Path(tmp)
        for node in set(NODES) | {"private"}:
            (root / node).mkdir()
            (root / node / "keep").write_text("untouched")
        mp.start_processes(rank_main, (root, case), nprocs=4, start_method="fork")
        return dict(payload_bytes_per_call=json.loads((root / "metrics").read_text()))
