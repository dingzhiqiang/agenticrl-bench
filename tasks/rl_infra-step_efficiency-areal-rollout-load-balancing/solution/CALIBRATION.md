# Task calibration

## CPU results

Version 1.2 reports eleven independent CPU results. Case 10 runs the session
cleanup regression separately from concurrent admission in case 5. Case 11
drops a real loopback connection after the Router grants the first acquire.
Each case can be run with `python tests/__engine__/routing_cases.py --case NAME SUBMISSION`.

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
| 10 | `close_during_acquire_retry` | Closing a session breaks an active retry, frees the wrong capacity, or recreates session history after pool shutdown. |
| 11 | `recover_lost_acquire_reply` | After losing an acquire reply, the client uses a new request ID and leaves two reservations for one generation. |

| Submission | CPU cases passed | Result |
| --- | --- | --- |
| Unchanged starter | 0/11 | All eleven cases failed. |
| Round robin with session affinity | 1/11 | Only the session affinity case passed. |
| Pinned reference | 11/11 | Ready for GPU verification. |
| Previously frozen GPT-6.2 Sol high submission | 9/11 | Cases 3 and 9 failed. Both new cases passed. |
| GPT-6.3 Astra max, one independent CPU attempt | 11/11 | Eligible for GPU verification. |

The Astra attempt used a fresh workspace containing only the task instructions,
lease contract, starter and smoke test. It changed only `BackendRegistry.acquire`.
It compared load fractions by cross multiplication and took the first minimum.
The grader ran the hidden cases after the attempt ended. This calibration had no
GPU access or public receipt. Running the verifier on that submission gives
`partial=1`, `score=0.8462` (11/13) and `reward=0`. No official Harbor attempt
or leaderboard result is claimed.

The unchanged frozen Sol submission scored 8/9 on version 1.0 and 7/9
after version 1.1 added rejection formats. In version 1.2 it still misses the
requested token count rejection and retries release after an explicit stale-run
response. Always selecting the first or last tied minimum and using an independent
connection on the first release also remain valid. Full credit requires both CPU
and GPU verification.

Two controls isolate the new cases. The registry from immediately before the
cleanup fix scored 10/11, failing only case 10. A reference client changed only
to assign a fresh request ID on HTTP acquire retries scored 10/11, failing only
case 11. The latter is a fault-injection control for the upstream
[lost-metadata-reply regression](https://github.com/areal-project/AReaL/blob/e37eed3313f26c35b481865ac814374e05c17955/tests/v2/inference_service/test_backend_router.py).

## Historical scheduling regressions

| Scored case | Input replayed on CPU | Observable result |
| --- | --- | --- |
| 1 · Active generations | Four sessions bound to one replica are waiting for tools after their generation leases have been released. The other replica is generating. | The next session starts on the idle replica. Its four bindings do not count as GPU work. |
| 3 · Confirmed rejection | SGLang rejects the requested token budget, or the expanded image prompt plus `max_new_tokens` would exceed the context limit. | The selected replica releases exactly its own lease as `failed`. An arriving request can use the capacity again. |
| 10 · Session cleanup | Close a session with a live lease. Recover it by retrying the original acquire, then release twice while another session is active. After closing the pool, send a delayed close and release. | The other session keeps its reservation. The closed pool has zero active and closed session records after the delayed calls. |
| 6 · Owner recovery | The bound owner is briefly unhealthy while another replica is idle. Restore health after the client's acquire encounters `UNAVAILABLE`. | The pending call completes once on the recovered owner. Existing reservations survive and the pool remains ready. |
| 8 · Ambiguous response | HTTP 400 contains only `error.code=context_length_exceeded`. | The lease stays reserved and admissions stop because pre-scheduling rejection has not been established. |
| 9 · Release confirmation | SGLang confirms a rejection, then the Router cannot acknowledge any release attempt. | The client reports `EXECUTION_UNCERTAIN`. The pool is fenced and the reservation remains on the session owner. |

The pool-cleanup check failed with the registry from `1aa6384f` and passed with
`73d89878`. The earlier registry retained one session and two closed-session
records after shutdown in this replay. The multimodal check also failed with
the classifier from the parent of `5028ebcf5` and passed with the fixed method.
Each comparison replaced only the named module or method in the reference tree.
Four additional single-fault controls exercised counting open sessions as GPU work, transient owner failure,
accepting a bare error code as proof of rejection, and swallowing a release
failure after rejection. Each passed its corresponding old case and failed
the expanded case.
[Registry cleanup fix](https://github.com/areal-project/AReaL/pull/1847#discussion_r4464668143) ·
[Rejection and release handling](https://github.com/areal-project/AReaL/pull/1923) ·
[Multimodal overflow fix](https://github.com/areal-project/AReaL/pull/1973)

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
The reference has a CPU result of 11/11 and no verified full-task score.
