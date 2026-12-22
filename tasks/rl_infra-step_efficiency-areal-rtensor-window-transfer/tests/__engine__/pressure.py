"""Measure complete turns in four Gloo processes. Record memory, Gloo traffic and recurring-turn CPU cost."""

import gc
import json
import multiprocessing as mp
import os
import pickle
import tempfile
import statistics
import time
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np
import torch.distributed as dist
import torch.multiprocessing as torch_mp
from areal.infra.rpc import node_shared_vision as vision
from vision import KEY, NODES, Tap, file_location, gather, mappings

M = 1024**2
FRAME = 65536
BUDGET = 12 * M
BLOB = 16 * 1024


def compact():
    # Twelve GRPO trajectories refer to one original and two related crops.
    x = torch.arange(99, dtype=torch.float32).reshape(9, 11)
    part = x[2:7].T
    rows = []
    for i in range(12):
        rows.append(
            {
                "attention_mask": (torch.arange(17) < i).long()[None, :],
                "input_ids": torch.arange(17)[None, :],
                "loss_mask": torch.ones(1, 17),
                "details": {"key": [i]},
                KEY: {"history": [x, part, x], "grid": torch.tensor([2, i])},
            }
        )
    out = vision.compact_trajectories(rows)
    assert len(out) == 12
    first = out[0][KEY]["history"][0]
    for i, (row, result) in enumerate(zip(rows, out, strict=True)):
        assert row.keys() == result.keys()
        for name in ("attention_mask", "loss_mask", "input_ids"):
            assert torch.equal(row[name][:, :i], result[name])
            result[name].fill_(-1)
            assert (row[name] >= 0).all()
        result["details"]["key"].append(3)
        assert row["details"]["key"] == [i]
        a, b, c = result[KEY]["history"]
        assert a is first and c is first
        assert torch.equal(b, part) and b.stride() == part.stride()
        assert b.data_ptr() - a.data_ptr() == part.data_ptr() - x.data_ptr()
        assert torch.equal(result[KEY]["grid"], torch.tensor([2, i]))


def anon(pid):
    try:
        for row in Path(f"/proc/{pid}/status").read_text().splitlines():
            if row.startswith("RssAnon:"):
                return int(row.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        return 0
    return 0


class Budget(Tap):
    def __init__(self, src, group, damage):
        super().__init__(src, group, damage)
        self.ops = self.control = self.probe_ns = 0
        self.bytes = {}
        self.messages = {}
        self.native_broadcast = dist.broadcast_object_list

    def charge(self, obj, active=True):
        self.ops += 1
        if active:
            t = time.process_time_ns()
            self.control += len(pickle.dumps(obj, protocol=5))
            # The observer serializes the object a second time to measure it.
            self.probe_ns += time.process_time_ns() - t

    def ordinary(self, data, *, src_rank, group, preserve_tensor_aliases):
        assert (src_rank, group, preserve_tensor_aliases) == (
            self.src,
            self.group,
            True,
        )
        self.calls += 1
        self.charge(data, dist.get_rank() == src_rank)
        objects = [data]
        self.native_broadcast(objects, src=src_rank, group=group)
        return objects[0]

    def observe(self, name):
        actual = getattr(dist, name)
        if name in ("recv", "irecv"):
            return self.wrap(name)

        def measured(*args, **kwargs):
            if name in ("send", "isend"):
                t = args[0] if args else kwargs["tensor"]
                dst = args[1] if len(args) > 1 else kwargs["dst"]
                assert dist.get_rank() == self.src and NODES[dst] != NODES[self.src]
                assert t.is_contiguous() and t.ndim == 1 and t.dtype == torch.uint8
                assert 0 < t.nbytes <= FRAME
                node = NODES[dst]
                self.bytes[node] = self.bytes.get(node, 0) + t.nbytes
                self.messages[node] = self.messages.get(node, 0) + 1
            elif name == "all_gather_object":
                self.charge(args[1] if len(args) > 1 else kwargs["obj"])
            elif name == "broadcast_object_list":
                src = args[1] if len(args) > 1 else kwargs.get("src", 0)
                self.charge(
                    args[0] if args else kwargs["object_list"], dist.get_rank() == src
                )
            else:
                self.charge(None, False)
            return actual(*args, **kwargs)

        return measured

    def install(self, scope):
        names = (
            "send",
            "recv",
            "isend",
            "irecv",
            "all_gather_object",
            "broadcast_object_list",
            "barrier",
        )
        hooks = {key: self.observe(key) for key in names}
        for name, hook in hooks.items():
            for symbol, value in list(vars(vision).items()):
                if value is getattr(dist, name):
                    scope.enter_context(patch.object(vision, symbol, hook))
        scope.enter_context(patch.multiple(dist, **hooks))


class Trainer:
    def __init__(self, rank, root):
        self.rank = rank
        self.root = root
        self.directory = root / NODES[rank]
        self.history = []
        self.impl = vision.NodeSharedVisionTransport(
            self.broadcast, node_name=NODES[rank], directory=str(self.directory)
        )

    def broadcast(self, *args, **kwargs):
        return self.meter.ordinary(*args, **kwargs)

    def deliver(
        self,
        data,
        src,
        expected,
        *,
        group=None,
        damage=False,
        resident=False,
        timed=False,
    ):
        members = (
            dist.get_process_group_ranks(group) if group is not None else list(range(4))
        )
        if isinstance(expected, int):
            expected = {
                NODES[r]: expected
                for r in members
                if NODES[r] != NODES[src] and expected
            }
        self.meter = m = Budget(src, group, damage and self.rank == 1)
        old = mappings(self.root) if damage else None
        if timed:
            dist.barrier(group=group)
        with ExitStack() as scope:
            m.install(scope)
            started = time.process_time_ns()
            try:
                got = self.impl(
                    data if self.rank == src else None,
                    src_rank=src,
                    group=group,
                    preserve_tensor_aliases=True,
                )
                self.elapsed = time.process_time_ns() - started - m.probe_ns
            except RuntimeError:
                if not damage:
                    raise
                got = None
            else:
                assert not damage and m.calls == 1
        records = gather((m.ops, m.control, m.bytes, m.messages), group)
        operations = max(x[0] for x in records)
        metadata = sum(x[1] for x in records)
        traffic, counts = records[members.index(src)][2:]
        assert traffic == expected, (traffic, expected)
        assert counts == {
            node: (n + FRAME - 1) // FRAME for node, n in expected.items()
        }
        limit = 2 if resident else 5
        # Other DP groups can have live files in this same directory.
        # Validate cleanup after every group has finished below.
        if damage:
            assert mappings(self.root) <= old
        self.history.append([sum(traffic.values()), metadata, operations, limit])
        return got

    def shared(self, t, group=None):
        members = (
            dist.get_process_group_ranks(group) if group is not None else list(range(4))
        )
        records = gather(file_location(t), group)
        for i, r in enumerate(members):
            for j, s in enumerate(members):
                assert (records[i] == records[j]) == (NODES[r] == NODES[s])


def check(t, ref):
    assert t.shape == ref.shape and t.dtype == ref.dtype and t.stride() == ref.stride()
    # The pressure fixtures use finite numbers. Bitwise exceptional values
    # and signed zero are checked independently in the delta test.
    assert torch.equal(t, ref)


def snapshot(t):
    device, inode, offset = file_location(t)
    return device, inode, offset


def history(a, x):
    # Eight PPO minibatches retain old images while just the grid and
    # view shape change. Rotation includes a non-leader on the source node.
    keep = []
    for step, source in enumerate((2, 1, 3, 0, 1, 2, 3, 1)):
        y = x.view(4096, -1) if step % 4 < 2 else x.view(6144, -1)
        if step % 2:
            y = y.T
        frames = [y, y[:, 1:17], y]
        got = a.deliver(
            {KEY: frames, "step": step},
            source,
            x.nbytes if not step else 0,
            resident=bool(step),
        )
        assert got["step"] == step
        first, crop, last = got[KEY]
        assert first is last
        check(first, y)
        check(crop, y[:, 1:17])
        assert (
            crop.data_ptr() - first.data_ptr() == y[:, 1:17].data_ptr() - y.data_ptr()
        )
        a.shared(first)
        if keep:
            assert snapshot(first) == snapshot(keep[0]), (
                "duplicated an unchanged live image"
            )
        keep.append(first)
    # The next trainer has evicted its own mapping but is now the
    # broadcaster. The other nodes retained theirs across the handoff.
    if a.rank == 1:
        a.impl.invalidate()
    fresh = a.deliver({KEY: [x, x[:5], x]}, 1, {})[KEY]
    check(fresh[0], x)
    assert fresh[0] is fresh[2]
    if a.rank != 1:
        assert snapshot(fresh[0]) == snapshot(keep[0])
    a.impl.invalidate()
    check(keep[0], x.view(4096, -1))


def sparse(a, x):
    # An RGB crop skips one channel and includes part of a previous crop.
    x = x.view(-1, 4)
    pixels = x[:, ::2]
    overlay = x[512:1536, 1]
    size = pixels.nbytes + overlay.nbytes
    for i, src in enumerate((1, 2, 3, 0)):
        if i == 1:
            x[37, 3] += 4
        if i == 2:
            x[1024, 1] += 16
        if i == 3:
            x[0, 0] += 16
            x[-1, 2] += 16
        z = a.deliver(
            {KEY: [pixels, overlay, pixels[3:375].T]},
            src,
            [size, 0, 4096, 4096 + size % 4096][i],
            resident=i == 1,
        )[KEY]
        check(z[0], pixels)
        check(z[1], overlay)
        check(z[2], pixels[3:375].T)
        assert (
            z[1].data_ptr() - z[0].data_ptr() == overlay.data_ptr() - pixels.data_ptr()
        )
        assert not z[0].as_strided((1,), (1,), z[0].storage_offset() + 3).item()
        a.shared(z[0])


def rollback(a, x):
    # A delayed read fault after at least one valid message must not
    # destroy the last good batch, including its unaffected second slot.
    y = x[:16384].clone()
    original = a.deliver({KEY: [x, y]}, 2, x.nbytes + y.nbytes)[KEY]
    # Source rotation during recovery. The new owner retains the input
    # but has released its previous output. A failed update must not
    # poison the per-slot delta used by the next successful attempt.
    if a.rank == 3:
        a.impl.invalidate()
    x.add_(1)
    a.deliver({KEY: [x, y]}, 3, x.nbytes, damage=True)
    x.sub_(1)
    clean = a.deliver({KEY: [x, y]}, 3, 0)[KEY]
    for before, now in zip(original, clean, strict=True):
        check(before, now)
        if a.rank != 3:
            assert snapshot(before) == snapshot(now)
    check(clean[0], x)
    x[:65536].add_(1)
    final = a.deliver({KEY: [x, y]}, 1, 65536 * x.element_size())[KEY]
    check(final[0], x)
    assert snapshot(final[1]) == snapshot(clean[1])


def many(a, x):
    # Twenty-four storages and eight crops, all kept live. Only a sparse
    # set changes. Slot boundaries rarely coincide with packet boundaries.
    fields = list(x.chunk(24))
    images = a.prepared

    keep = []
    for step, src in enumerate((3, 2, 0, 1, 3)):
        start = step - 1
        if step:
            for t in images[start::4]:
                t[100] += 3
                t[-1] += 4
        changed = sum(4096 + (t.nbytes % 4096 or 4096) for t in images[start::4])
        refs = images + [t[15:70] for t in images[:8]]
        metadata = bytes(range(256)) * 15
        out = a.deliver(
            {KEY: refs, "tokens": metadata}, src, changed if step else x.nbytes
        )
        assert out["tokens"] == metadata
        got = out[KEY]
        for k, (v, ref) in enumerate(zip(got, refs, strict=True)):
            check(v, ref)
            if k < 24 and step and k % 4 != start:
                assert snapshot(keep[-1][k]) == snapshot(v)
        assert len({t.data_ptr() for t in got[:24]}) == 24
        keep.append(got)
    for i, t in enumerate(keep[0][:24]):
        check(t, fields[i])


def branches(a, x, groups):
    # Two independent DP groups, then a wider parent with a partial eviction.
    # Each pair chooses a different number of calls.
    first = a.rank in (0, 3)
    group = groups[0 if first else 1]
    src = 3 if first else 2
    old = a.deliver({KEY: x}, src, x.nbytes, group=group)[KEY]
    if first:
        check(a.deliver({KEY: x}, 0, 0, group=group, resident=True)[KEY], x)
    else:
        a.impl.invalidate(group)
    outer = a.deliver({KEY: x}, 1, x.nbytes)[KEY]
    if a.rank == 2:
        a.impl.invalidate()
    check(a.deliver({KEY: x}, 3, {"a": x.nbytes})[KEY], x)
    result = a.deliver(
        {KEY: x}, src, 0 if first else x.nbytes, group=group, resident=first
    )[KEY]
    check(result, x)
    check(outer, x)
    check(old, x)
    assert snapshot(outer)[:2] != snapshot(old)[:2]
    if first:
        assert snapshot(old) == snapshot(result)
    # Only the new source drops its subgroup mapping. Deliver a
    # block-sized delta to its warm partner. The parent stays warm.
    if a.rank == src:
        a.impl.invalidate(group)
    x[0] += 2
    refreshed = a.deliver({KEY: x}, src, 4096, group=group)[KEY]
    check(refreshed, x)
    x[0] -= 2
    check(result, x)
    # Closing one trainer role cannot drop the parent group's cached batch.
    a.impl.invalidate(group)
    check(a.deliver({KEY: x}, 0, 0, resident=True)[KEY], x)


def trajectories(a, x):
    # Independent padded rows share one image throughout the rollout.
    # Payload keeps growing in logical terms, while physical input does not.
    saved = []
    for step, src in enumerate((2, 3, 1, 0)):
        rows = [
            {
                "attention_mask": (torch.arange(32) < 8 + k + step).long()[None, :],
                "input_ids": torch.arange(32)[None, :],
                KEY: [x, x[7:109]],
            }
            for k in range(12)
        ]
        if a.rank == src:
            rows = vision.compact_trajectories(rows)
            assert len(rows) == 12
            for k, row in enumerate(rows):
                assert list(row["input_ids"].shape) == [1, 8 + k + step]
                assert row[KEY][0] is rows[0][KEY][0]
        # Tokens follow the trainer's ordinary path. Send only compact lengths
        # as ordinary metadata on this synthetic 12-turn replay.
        data = {
            "lengths": [r["input_ids"].shape[1] for r in rows],
            KEY: [r[KEY] for r in rows],
        }
        got = a.deliver(data, src, x.nbytes if not step else 0, resident=bool(step))
        assert got["lengths"] == list(range(8 + step, 20 + step))
        for im, crop in got[KEY]:
            assert im is got[KEY][0][0]
            check(crop, x[7:109])
        image = got[KEY][0][0]
        check(image, x)
        if saved:
            assert snapshot(image) == snapshot(saved[0])
        saved.append(image)


def clock_budget(size, sparse):
    # Same process, single-threaded byte copy. Prefault both operands and
    # keep them alive until sampling finishes, outside the participant budget.
    src = np.full(size, 71, dtype=np.uint8)
    dst = np.empty_like(src)
    times = []
    for _ in range(16):
        t = time.process_time_ns()
        np.copyto(dst, src)
        times.append(time.process_time_ns() - t)
    copy = statistics.median(times[3:])
    return (src, dst), copy, (6 if sparse else 2) * copy + 2_000_000


def recurring(a, x, name, groups):
    # A burst of turns at a fixed actor source. Verify every output,
    # including the small mutable input, outside the timed interval.
    group = None
    src = 2
    small = []
    if name == "many":
        views = a.prepared + [t[:16] for t in a.prepared[:6]]
        small = [
            torch.arange(128, dtype=torch.float32),
            torch.ones(2048, dtype=torch.float32),
        ]
    elif name == "history":
        views = [x.view(6144, -1).T, x[5:195], x]
    elif name == "sparse":
        t = x.view(-1, 4)
        views = [t[:, ::2], t[512:1536, 1], t[3:80, ::2].T]
    elif name == "branches":
        first = a.rank in (0, 3)
        group = groups[0 if first else 1]
        src = 3 if first else 2
        views = [x[177:317], x]
        small = [torch.arange(32, dtype=torch.float32)]
    elif name == "rollback":
        src = 0
        views = [x]
        small = [torch.ones(16384, dtype=torch.bfloat16)]
    else:
        # Tool replies are separate mutable observations for these rows.
        views = [t for i in range(12) for t in (x, x[i : i + 37])]
        small = [torch.full((64,), j + 1, dtype=torch.float16) for j in range(6)]
    # Start a new training window. Nothing from this setup is timed.
    a.impl.invalidate(group)
    initial = sum(t.nbytes for t in small) + x.nbytes
    if name == "sparse":
        initial = x.nbytes // 2 + 2048
    data = {KEY: views + small, "turn": 0}
    prior = a.deliver(data, src, initial, group=group)[KEY]
    measured = []
    for i in range(1, 15):
        data["turn"] = i
        # A new observation may arrive through a producer-owned CPU buffer.
        # Source identity, strides and PyTorch's version counter can stay fixed.
        if name == "sparse":
            t[i, 3] = i
        expected = 0
        refresh = name not in ("many", "trajectories") or i % 3 == 0
        if refresh:
            for field in small:
                field.view(torch.int16).numpy()[0] = i
                expected += min(field.nbytes, 4096)
        got = a.deliver(
            data, src, expected, group=group, resident=not expected, timed=True
        )
        assert got["turn"] == i
        result = got[KEY]
        assert len(result) == len(views) + len(small)
        for value, ref in zip(result, views + small, strict=True):
            check(value, ref)
        for k in range(len(views)):
            assert snapshot(result[k]) == snapshot(prior[k])
        if name == "trajectories":
            assert len(
                {t.untyped_storage()._cdata for t in result[-len(small) :]}
            ) == len(small)
        for k in range(1, len(small) + 1):
            assert prior[-k].view(torch.int16)[0].item() != i
        prior = result
        if i > 3:
            measured.append(a.elapsed)
    # An untimed update in the underlying CPU buffer invalidates a large
    # image without changing its Python identity or PyTorch version counter.
    # A cache shortcut must not make future changes invisible.
    base = a.prepared[0] if name == "many" else x
    buf = base.view(torch.int16).numpy()
    saved = int(buf[0])
    buf[0] ^= 0x100
    updated = a.deliver(data, src, 4096, group=group)[KEY]
    for actual, ref in zip(updated, views + small, strict=True):
        check(actual, ref)
    buf[0] = saved
    for actual, ref in zip(prior, views + small, strict=True):
        check(actual, ref)
    return statistics.median(measured)


def run(rank, root, name, baseline):
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=18),
    )
    try:
        groups = []
        if name == "branches":
            groups = [
                dist.new_group(members, backend="gloo", timeout=timedelta(seconds=15))
                for members in ([0, 3], [1, 2])
            ]
        a = Trainer(rank, root)
        mbytes = {
            "many": 19,
            "sparse": 18,
            "rollback": 20,
            "branches": 13,
            "history": 24,
            "trajectories": 21,
        }[name]
        x = torch.empty(mbytes * M // 2, dtype=torch.bfloat16)
        x.view(-1, 1024).copy_(torch.arange(1024) % 64)
        if name == "many":
            for i, t in enumerate(x.chunk(24)):
                t[0] = i // 2
        # Warm the runtime, Gloo serializers, out-of-place arithmetic and
        # interpreter. Invalidate the warmup before taking the baseline.
        if name == "trajectories":
            token = torch.arange(123)[None, :]
            vision.compact_trajectories(
                [
                    {
                        "attention_mask": token < 20,
                        "input_ids": token,
                        KEY: [x[:3].clone()],
                    }
                ]
            )
        a.meter = Budget(0, None, False)
        z = a.impl(
            {KEY: torch.ones(1024)} if not rank else None,
            src_rank=0,
            preserve_tensor_aliases=True,
        )
        del z
        a.impl.invalidate()
        if name == "many":
            # These independent storages are input, allocated outside the budget.
            fields = [part.clone() for part in x.chunk(24)]
            a.prepared = fields
        extra = {
            "many": 8704,
            "rollback": 32768,
            "branches": 128,
            "trajectories": 768,
        }.get(name, 0)
        span = x.nbytes + extra - (2 if name == "sparse" else 0)
        buffers, copy_ns, limit_ns = clock_budget(span, name == "sparse")
        gc.collect()
        gather(0)
        baseline[rank] = anon(os.getpid())
        assert baseline[rank] > 0
        if groups:
            branches(a, x, groups)
        else:
            globals()[name](a, x)
        elapsed = recurring(a, x, name, groups)
        assert buffers[0].nbytes == span
        (root / f"cpu-{rank}").write_text(json.dumps([copy_ns, elapsed, limit_ns]))
        a.impl.invalidate()
        for group in groups:
            if group != dist.GroupMember.NON_GROUP_MEMBER:
                a.impl.invalidate(group)
        a.meter = None
        dist.barrier()
        assert not mappings(root), "leaked file mappings"
        assert not list(a.directory.iterdir())
        (root / str(rank)).write_text(json.dumps(a.history))
    finally:
        dist.destroy_process_group()


def exercise(name):
    if name == "compact":
        return compact()
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    baseline = mp.get_context("fork").Array("q", 4, lock=False)
    peak = [0] * 4
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for node in set(NODES):
            (root / node).mkdir()
        ctx = torch_mp.start_processes(
            run, (root, name, baseline), nprocs=4, join=False, start_method="fork"
        )
        while True:
            for i, pid in enumerate(ctx.pids()):
                if baseline[i]:
                    peak[i] = max(peak[i], anon(pid) - baseline[i])
            if ctx.join(timeout=0.002):
                break
        turns = [json.loads((root / str(rank)).read_text()) for rank in range(4)]
        failures = set()
        if max(peak) > BUDGET:
            failures.add(
                f"extra anonymous resident bytes per rank {peak} exceed {BUDGET}"
            )
        for rows in turns:
            for i, (_, size, ops, limit) in enumerate(rows):
                if size > BLOB:
                    failures.add(f"turn {i} used {size} control bytes (max {BLOB})")
                if ops > limit:
                    failures.add(
                        f"turn {i} used {ops} control operations (max {limit})"
                    )
        cpu = [json.loads((root / f"cpu-{rank}").read_text()) for rank in range(4)]
        for rank, (copy_ns, elapsed, limit_ns) in enumerate(cpu):
            if elapsed > limit_ns:
                failures.add(
                    f"rank {rank} needs {elapsed / 1e6:.2f} ms CPU per turn, budget {limit_ns / 1e6:.2f} ms"
                )
        assert not failures, ", ".join(sorted(failures))
        return dict(cpu_ns=cpu, extra_anon_bytes=peak, turns=turns)
