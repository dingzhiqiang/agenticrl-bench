# SPDX-License-Identifier: Apache-2.0
"""Training-side distribution of CPU multimodal inputs. See protocol.md."""

from __future__ import annotations

from collections.abc import Callable

BLOCK_BYTES = 4096
MESSAGE_BYTES = 65536


class NodeSharedVisionTransport:
    """The compatibility path broadcasts even the largest image to every rank."""

    def __init__(
        self, broadcast_container: Callable, *, node_name: str, directory: str
    ):
        self.broadcast_container = broadcast_container
        self.node_name = node_name
        self.directory = directory

    def invalidate(self, group=None):
        """Drop this rank's previous vision batch in this parent group."""

    def __call__(self, data, src_rank=0, group=None, *, preserve_tensor_aliases=False):
        return self.broadcast_container(
            data,
            src_rank=src_rank,
            group=group,
            preserve_tensor_aliases=preserve_tensor_aliases,
        )


def compact_trajectories(rows: list[dict]) -> list[dict]:
    """Trim padding before actor distribution. Input token tensors have shape [1, T]."""
    import copy

    result = []
    for row in rows:
        n = int(row["attention_mask"].sum())
        item = {
            k: v[:, :n].clone()
            if k in ("attention_mask", "input_ids", "loss_mask")
            else copy.deepcopy(v)
            for k, v in row.items()
        }
        result.append(item)
    return result
