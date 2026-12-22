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
writes `score` as scenarios passed divided by 13 and `reward` as the all-pass gate.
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
failure recovery. The last check takes its source images from the live
rollout process. These checks require loopback, /proc and a writable
shared /dev/shm. Each of the 13 scenarios earns one point only when all
its constituent checks pass.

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
