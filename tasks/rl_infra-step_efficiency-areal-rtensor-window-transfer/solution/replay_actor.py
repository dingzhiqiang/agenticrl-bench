"""Optional Golden replay. Inspect four ranks' output mappings and Gloo sends."""

import json
import os
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

MiB = 1024**2
KEY = "multi_modal_inputs"


def locate(tensor):
    ptr = tensor.data_ptr()
    for line in Path("/proc/self/maps").read_text().splitlines():
        region, mode, offset, device, inode, *path = line.split()
        low, high = (int(s, 16) for s in region.split("-"))
        if low <= ptr < high:
            assert mode.endswith("s") and "(deleted)" in path
            return device, inode, int(offset, 16) + ptr - low
    raise RuntimeError("Missing file mapping")


def ordinary(value, *, src_rank, group, preserve_tensor_aliases):
    values = [value]
    dist.broadcast_object_list(values, src=src_rank, group=group)
    return values[0]


def run(rank, root, submission):
    sys.path.insert(0, submission)
    from areal.infra.rpc.node_shared_vision import NodeSharedVisionTransport

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        world_size=4,
        rank=rank,
        timeout=timedelta(seconds=90),
    )
    try:
        node = str(rank % 2)
        share = NodeSharedVisionTransport(
            ordinary, node_name=node, directory=str(root / node)
        )
        original = dist.send
        measured = []

        def observe(tensor, *args, **kwargs):
            measured.append(tensor.nbytes)
            return original(tensor, *args, **kwargs)

        # One 64 MiB image, a crop and a repeated reference on each turn.
        image = (
            torch.arange(4096, dtype=torch.int16).repeat(8192, 1).view(torch.bfloat16)
        )
        for step, expected in enumerate((64 * MiB, 4096, 0)):
            if step == 1:
                image.view(torch.int16)[100, 500] = 17
            source = 2 if step != 2 else 3
            batch = {KEY: [image, image[90:130], image]} if rank == source else None
            measured.clear()
            with patch.object(dist, "send", observe):
                got = share(batch, src_rank=source, preserve_tensor_aliases=True)[KEY]
            assert got[0] is got[2]
            assert torch.equal(got[0].view(torch.int16), image.view(torch.int16))
            assert got[1].data_ptr() == got[0].data_ptr() + 90 * 4096 * 2
            records = [None] * 4
            dist.all_gather_object(
                records, (locate(got[0]), sum(measured), len(measured))
            )
            locations, sizes, counts = zip(*records, strict=True)
            assert locations[0] == locations[2] and locations[1] == locations[3]
            assert locations[0][:2] != locations[1][:2]
            assert sum(sizes) == expected
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            turn=step,
                            mapped_image_MiB=2 * image.nbytes // MiB,
                            logical_image_MiB=4 * image.nbytes // MiB,
                            gloo_bytes=sum(sizes),
                            messages=sum(counts),
                        )
                    ),
                    flush=True,
                )
            del got
        share.invalidate()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python replay_actor.py SUBMISSION")
    if shutil.disk_usage("/dev/shm").free < 300 * MiB:
        raise SystemExit("Allow at least 300 MiB free shared memory")
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root = Path(tmp)
        for node in ("0", "1"):
            (root / node).mkdir()
        mp.spawn(run, (root, str(Path(sys.argv[1]).resolve())), nprocs=4)
