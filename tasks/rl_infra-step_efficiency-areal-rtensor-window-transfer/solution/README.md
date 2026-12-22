# Reproduce the RTensor benchmark

[Problem](../instruction.md) · [Contract](../environment/protocol.md) · [Calibration](CALIBRATION.md) · [Source and adaptations](../NOTICE.md)

## Harbor 0.23.0

Run from the benchmark checkout with the repository's supported provider.

```bash
task=rl_infra-step_efficiency-areal-rtensor-window-transfer
bash run/run.sh "$task" --agent oracle --print-config
bash run/run.sh "$task" --agent nop
bash run/run.sh "$task" --agent oracle
```

Both environments use Linux x86-64 CPU PyTorch. The agent receives the
starter and a smoke test. The Oracle runs [solve.sh](solve.sh) to apply
[transport.patch](transport.patch) in the agent environment. At collection,
the verifier receives two Python modules and their checksums. It supplies
its own address helpers and test cases in a separate image. The submitted
code runs as an unprivileged user in a fresh interpreter per check.
The agent and verifier each have a four-CPU, 8 GiB budget.

## Local run

Use Linux x86-64 with Python 3.12, writable `/dev/shm`, loopback networking,
Git and `harbor-rewardkit==0.2.3` on PATH. Run from the task directory.
Keep the temporary submission outside the checkout so `git apply` operates
at the submission root.

```bash
set -eu
work=$(mktemp -d)
python3.12 -m venv "$work/runtime"
"$work/runtime/bin/pip" install -r environment/requirements.txt
python3.12 -m venv "$work/rewards"
"$work/rewards/bin/pip" install harbor-rewardkit==0.2.3 litellm==1.103.0
export PATH="$work/runtime/bin:$work/rewards/bin:$PATH"
export BENCH_SUBMISSION="$work/submission"
mkdir "$BENCH_SUBMISSION"
cp -R environment/areal environment/smoke.py "$BENCH_SUBMISSION/"
BENCH_LOG_DIR="$work/starter" bash tests/test.sh
bash solution/solve.sh
BENCH_LOG_DIR="$work/golden" bash tests/test.sh
cat "$work"/{starter,golden}/reward.json
```

Run as a regular user. In a root-run environment set `BENCH_WORKER` to
an unprivileged account with access to the Python interpreter and its
libraries. The default account in the verifier image is `agent`.

## Reading failures

`cases.json` reports each check and the failing assertion or error. The
live case also reports logical and transferred payload sizes. RewardKit
writes `score` as scenarios passed divided by nine and `reward` as the all-pass gate.
The smoke test is intentionally unscored.

[Producer checks](../tests/__engine__/producer.py) examine bytes and
resource lifetime without the participant's reader. [Actor checks](../tests/__engine__/consumer.py)
supply descriptors independently of the participant's producer. This
catches pairs of mutually compatible errors. [The live check](../tests/__engine__/live.py)
combines both roles across processes. Native READ completion is simulated,
so these results establish no RDMA throughput or end-to-end training gain.

[Vision checks](../tests/__engine__/vision.py) launch four Gloo ranks on
Linux. The verifier assigns the same node name to ranks 0 and 2 and
distinct names to ranks 1 and 3. It checks Gloo messages, kernel mapping
identities, old views after eviction, per-group traffic and collective
failure recovery. The last check combines a live rollout process with 15
simulated remote peers. A Python audit hook delays the first local shared
memory open. The other workers must make progress while that call waits,
even with one thread in the default executor. A native open outside the
hook may complete first. The actor must deliver the resulting images to
the four training ranks. These checks require loopback, /proc and a writable
shared /dev/shm. Each of the nine scenarios earns one point only when all
its constituent checks pass.

[Pressure checks](../tests/__engine__/pressure.py) start four fresh ranks
per replay. Each rank builds its inputs, warms up PyTorch and Gloo, then
drops the warmup cache. The parent samples Linux `RssAnon` for each child
during the workload, polling for exit at two millisecond intervals. Peak
growth is measured above that rank's baseline. This is a sampled peak and
can miss short transients. The output files live under the verifier's
temporary directory. File-backed and anonymous pages are accounted for
separately. These checks require readable `/proc` entries for child
processes. Allow 1 GiB free on the temporary filesystem.

For each call the instrumented Gloo methods report pixel message counts
and sizes, the total serialized input to control operations across ranks,
and the maximum number of control operations on any one rank. The supplied
callback counts once. The barrier counts once with zero bytes. The report
stores `extra_anon_bytes` by rank and rows of
`[payload_bytes, control_bytes, operations, allowed_operations]` in `turns`.
Only the pressure runs enforce the benchmark limits. The verifier runs
these scenarios sequentially so each has access to the full CPU allocation.

## Recurring turn cost

Each pressure workload reserves two byte arrays before the RSS baseline.
Every rank times 16 single-threaded NumPy copies of the workload's total
storage span. The median of the last 13 is its local copy cost. A sparse
workload gets six such copies plus 2 ms per turn. Other workloads get
two copies plus 2 ms. This calibrates the allowance on the test host.

After testing the original workload, each group fills the cache, runs
three warmup turns and measures eleven more. The verifier times the
distribution call with `time.process_time_ns`. This includes CPU time on
background threads in the process. It excludes the test's synchronization
before the call, the observer's extra serialization to count bytes, and
subsequent output verification. A separate watchdog bounds deadlocks.
The 12-trajectory workload includes six small tool observations.
The history, subgroup and rollback replays also evict a source mapping
while peers still hold the previous batch. A node that retained the
image should receive only changed blocks, including after a failure.
Every rank must meet its own median CPU budget. The `cpu_ns` array holds
one `[copy_cost, median_turn_cost, budget]` row per rank.

The inputs include recurring views, a changed region outside the crop,
occasional observations, or a small update on every turn. All results
are checked. An untimed final write through NumPy checks that a change
to large source data becomes visible even when the tensor's identity
and PyTorch version counter have stayed the same. For a reproduction,
give the verifier four CPU cores and avoid unrelated CPU-heavy processes
on those cores. Host contention can still affect CPU measurements.

To reproduce a partial implementation, start with a fresh copy of the
starter and copy either patched module into its corresponding location.
Run the verifier with `BENCH_SUBMISSION` set to that copy.

## Optional scale checks

For a larger, unscored experiment, keep the patched submission and run
`python solution/replay_large.py "$BENCH_SUBMISSION"` in the runtime
environment. This needs at least 256 MiB free in `/dev/shm` and several
GiB of host memory. A stock Docker container may need a larger
`--shm-size`. The scored live test uses windows smaller than 48 KiB.

The rollout worker serves two BF16 shards of 192 MiB and 128 MiB. The
actor requests the first, second and first again. The 512 MiB output
requires two payloads of 256 MiB and 64 MiB. On a second fetch the worker
replaces the second shard between windows. The old snapshot must fail.
The script then starts a fresh fetch and compares the new bits. All
three trials check worker cleanup. Reported times include validation.

For the training side run
`python solution/replay_actor.py "$BENCH_SUBMISSION"` with the Golden
implementation and at least 300 MiB free in `/dev/shm`. The script starts
four Gloo ranks across two simulated nodes. It checks mapping identities
and counts the bytes sent by the Golden implementation for a 64 MiB BF16
image, one changed pixel, then a change of source rank. The mapped byte
count covers the current output image only. Exclude the input, mapping
headers, temporary buffers and any prior cached batch from this figure.
