# Task calibration

## CPU results

The four columns follow the scored cases in [routing_cases.py](routing_cases.py).
Each of the four cases has a control submission that fails only that case.

| Submission | Reuse released capacity | Concurrent weighted admission | Session through weight update | Fence uncertain session |
| --- | --- | --- | --- | --- |
| Unchanged round-robin starter | Fail | Fail | Fail | Fail |
| Round robin with session affinity | Fail | Fail | Fail | Fail |
| Pinned reference | Pass | Pass | Pass | Pass |
| Lost release cannot recover over an independent connection | Fail | Pass | Pass | Pass |
| Only compare the first two healthy replicas | Pass | Fail | Pass | Pass |
| Send generation on an acquire reply returned after pause | Pass | Pass | Fail | Pass |
| Previously frozen agent submission | Pass | Pass | Pass | Fail |

The frozen agent sent release twice after an explicit HTTP 409 `STALE_RUN`;
the contract requires one attempt. This was a regrade of an existing submission.

Sixteen source trees were checked. Other controls included always choosing the
first or last replica on a valid tie, and starting release on an independent
connection. All three passed. Additional negative controls exercised raw-count
routing, always preferring the larger capacity, lifetime counts, missing
affinity, rejection of an existing acquire while paused and text-only overflow
classification.

## Real two-GPU replay

Each of two NVIDIA L20D GPUs served its own Qwen3-0.6B BF16 SGLang replica.
With two long requests running on one replica, the reference sent a new
session to the idle replica in both mirror configurations. The short response
arrived about ten seconds before the earliest long request finished. The
second turn stayed on its original replica. Round robin with affinity sent a
new session to the busy replica in the negative control.

Two paired repetitions per traffic profile compared the reference Router
with round robin plus affinity. Each short wave contained 13 two-turn sessions.

| Traffic | Short-session P95, round robin → reference | Effective short output tokens/s, round robin → reference |
| --- | --- | --- |
| Skewed | 8.48 → 7.46 s | 147.6 → 167.5 |
| Uniform | 3.66 → 3.74 s | 341.9 → 335.3 |

On skewed traffic the difference between the two GPUs' average NVML GPM
`SM_UTIL` readings decreased from 2.25 to 1.60 percentage points.
These measurements describe this workload; the grader has no fixed speedup threshold.

## Full training status

The standalone replay ran with SGLang 0.5.20. The Megatron/AWEX training
pilot used the pinned SGLang 0.5.10.post1 and PyTorch 2.9.1+cu129.
Both replicas registered and the Router reached READY v0. Both SGLang
schedulers then reported a CUDA kernel image unavailable for the device;
standalone warm-up reproduced the error with that runtime. The two completed
training steps and both replicas' v1/v2 weight receipts are still unverified.
The reference has a CPU result of 4/4 and no verified full-task score.
