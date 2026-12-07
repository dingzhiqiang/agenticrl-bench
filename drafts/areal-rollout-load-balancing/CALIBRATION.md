# Task calibration

## CPU results

The grader runs and reports nine CPU cases independently. With the original
16 calibration trees, combining the nine verdicts under the earlier four
headings reproduced every earlier group result. Four additional controls
bring the calibration set to 20 trees. For each case below, the named error
failed that case and passed the other eight.

| # | Grader case | Error isolated by this case |
| --- | --- | --- |
| 1 | `equal_capacity_balancing` | A sessionless arrival always takes the first healthy replica. |
| 2 | `recover_lost_release` | Release cannot recover after the original connector closes. |
| 3 | `release_rejected_generation` | The classifier recognizes text overflow but misses expanded multimodal overflow. |
| 4 | `weighted_replica_selection` | The Router considers only the first two healthy replicas. |
| 5 | `concurrent_weighted_admission` | A duplicate acquire can recover only the most recently admitted request. |
| 6 | `session_affinity` | A bound session changes owners when its replica becomes unhealthy. |
| 7 | `weight_update_routing` | The sender uses an acquire reply from before the pause to generate. |
| 8 | `fence_ambiguous_generation` | The classifier treats every HTTP 400 as a confirmed rejection. |
| 9 | `fence_unconfirmed_release` | The frozen agent retries release after an explicit HTTP 409 STALE_RUN. |

| Submission | CPU cases passed | Result |
| --- | --- | --- |
| Unchanged starter | 0/9 | All nine cases failed. |
| Round robin with session affinity | 1/9 | Only the session affinity case passed. |
| Pinned reference | 9/9 | Ready for GPU verification. |
| Previously frozen agent submission | 8/9 | Only the release-confirmation case failed. |

The frozen submission was regraded from its existing source. Always choosing
the first or last replica on a valid tie and starting release on an independent
connection each passed 9/9. Case counts are diagnostic; full credit also
requires successful public and held-out GPU runs.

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
The reference has a CPU result of 9/9 and no verified full-task score.
