# AReaL RTensor transport

This task adapts the [RTensor transport](https://github.com/areal-project/AReaL/blob/c88f3524574258c6ebb64d8a31c707b2c1359b9c/areal/infra/rpc/rdma_tensor_batch.py),
[node-shared vision transport](https://github.com/areal-project/AReaL/blob/c88f3524574258c6ebb64d8a31c707b2c1359b9c/areal/infra/rpc/node_shared_vision.py)
and [address parsing helpers](https://github.com/areal-project/AReaL/blob/c88f3524574258c6ebb64d8a31c707b2c1359b9c/areal/utils/network.py)
from AReaL commit `c88f3524574258c6ebb64d8a31c707b2c1359b9c`,
released under the [Apache License 2.0](environment/LICENSE-AReaL).

The starter retains the tensor byte helpers, slot pool, job-token checks,
consumer copy primitive and transport settings. It uses standard logging,
local address discovery and a device interface without the Mooncake helper.
The worker and client implement only a small local transfer. The reference
patch adapts the original window protocol and adds per-window admission,
bounded retries, cancellation accounting, quarantine on failed retirement
and a batch entry point for multiple workers.

The training side retains the container broadcast interface and node-local
mapping model. This exercise adds overlapping views, block reuse across
turns, explicit cache eviction and recovery from corrupted transfers. Its
constructor takes the mapping directory directly. These extensions are
specific to the exercise.

The reduced trajectory compactor reproduces the image alias issue in
[AReaL #1953](https://github.com/areal-project/AReaL/pull/1953). It trims
right-padded single-row token inputs. Window and lease scenarios are
based on [AReaL #2165](https://github.com/areal-project/AReaL/pull/2165).
Memory, message and CPU budgets are benchmark requirements for the synthetic
workloads. The benchmark uses an in-process adapter for native transfers.

The workload uses generated tensors. No training data, images, private
traces, service credentials or model weights are included.
