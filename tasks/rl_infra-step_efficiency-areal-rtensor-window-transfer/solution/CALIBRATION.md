# RTensor delivery from rollout to PPO

[Task](../instruction.md) · [Contract](../environment/protocol.md) · [Golden patch](transport.patch) · [Reproduction](README.md)

## Results

| Submission | Transfer /5 | Gloo /7 | Combined /1 | Total | Score | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Golden (Oracle) | 5 | 7 | 1 | 13/13 | 1.0000 | 1 |
| Astra A | 5 | 7 | 1 | 13/13 | 1.0000 | 1 |
| Astra B | 5 | 7 | 1 | 13/13 | 1.0000 | 1 |
| Astra C | 5 | 7 | 1 | 13/13 | 1.0000 | 1 |
| Starter | 0 | 0 | 0 | 0/13 | 0.0000 | 0 |
| Transport only | 5 | 0 | 0 | 5/13 | 0.3846 | 0 |
| Training only | 0 | 7 | 0 | 7/13 | 0.5385 | 0 |

Each scenario earns one point only when every check in it passes.
RewardKit reports the fraction of 13 scenarios as `score` and requires
13/13 for binary `reward`. The public smoke test carries no points.
The two partial controls apply the Golden patch to one module at a time.

Three independent GPT-6.3 Astra max sessions received separate copies of
the same starter, public instructions, contract and smoke test. They had
local Python libraries and no access to other attempts, the Golden answer
or grading feedback. Each submitted once. We scored the first evaluation
and ran the unchanged submissions twice more to check stability. These
are local trials with separate working directories on one host.

**Calibration is still too easy for this model.** All three independent
submissions passed every scenario. All three also matched the Golden
payload counts on both optional replays. The two partial controls show
that either part can earn credit independently, but this sample provides
no separation among the three complete implementations. The first run
and both stability reruns agreed in every scenario.

## Scenario results

| ID | Scenario | Golden | Astra A | Astra B | Astra C |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `worker.packing` | Pass | Pass | Pass | Pass |
| 2 | `worker.leases` | Pass | Pass | Pass | Pass |
| 3 | `actor.batch` | Pass | Pass | Pass | Pass |
| 4 | `actor.progress` | Pass | Pass | Pass | Pass |
| 5 | `rollout.live` | Pass | Pass | Pass | Pass |
| 6 | `vision.containers` | Pass | Pass | Pass | Pass |
| 7 | `vision.backing` | Pass | Pass | Pass | Pass |
| 8 | `vision.crops` | Pass | Pass | Pass | Pass |
| 9 | `vision.delta` | Pass | Pass | Pass | Pass |
| 10 | `vision.eviction` | Pass | Pass | Pass | Pass |
| 11 | `vision.mount` | Pass | Pass | Pass | Pass |
| 12 | `vision.corruption` | Pass | Pass | Pass | Pass |
| 13 | `vision.training` | Pass | Pass | Pass | Pass |

The transfer scenarios retain 16 checks from a narrower pilot. Seven
additional checks exercise the training side independently. The last one
connects the two modules. Each check runs in a fresh interpreter. The
verifier starts four Gloo ranks for each training scenario. Ranks 0 and 2
share a directory, while ranks 1 and 3 each have their own. The overlapping
subgroup contains global ranks 0, 2 and 3.

| ID | Behavior checked | One fault per diagnostic run |
| ---: | --- | --- |
| 1 | [Packing](../tests/__engine__/producer.py) handles unaligned mixed types, bounded slices of large views and failed setup. | Ignore a window offset, materialize the entire view, or leak a slot on setup failure. |
| 2 | [Leases](../tests/__engine__/producer.py) isolate full paths, retire registrations and race eight acknowledgements with expiry. | Overbook local capacity, reuse a failed registration, or forget successful acknowledgements. |
| 3 | [Batch integrity](../tests/__engine__/consumer.py) checks order, snapshot, descriptors and output budget. | Alias duplicates, ignore changed versions, accept a boolean offset, or charge only unique bytes. |
| 4 | [Progress](../tests/__engine__/consumer.py) covers retries, uncertain reads, admission, cancellation and multiple workers. | Make a fourth attempt, ACK a failed read, bypass a waiter, return a permit early, or abandon a sibling. |
| 5 | [Live rollout](../tests/__engine__/live.py) replaces a shard after a window, rejects the continuation and serves a fresh request. | Omit versions on continuation. |
| 6 | [Containers](../tests/__engine__/vision.py) preserve namedtuples, grids, repeated references and equal independent tensors. | Break repeated object identity. |
| 7 | [Backing](../tests/__engine__/vision.py) compares kernel file identities and offsets across ranks and retains a view through eviction. | Return private clones. |
| 8 | [Crops](../tests/__engine__/vision.py) cover an overlapping transpose, sparse rows, a scalar, 3.6 billion logical elements and changes in unused gaps. | Ship unreferenced storage. |
| 9 | [Deltas](../tests/__engine__/vision.py) cover signed zero, a NaN payload, a short tail, coalescing and layout changes. | Reuse blocks despite a changed layout. |
| 10 | [Eviction](../tests/__engine__/vision.py) alternates sources and groups with asymmetric cache loss. | Treat a single remaining rank as a node hit. |
| 11 | [Mapping failures](../tests/__engine__/vision.py) cover a private mount, a same-size unrelated file and failure on a previously healthy remote node. | Trust only file size. |
| 12 | [Corruption](../tests/__engine__/vision.py) flips a byte in the second receive and verifies collective abort, cache preservation and a fresh transfer. | Commit a damaged batch. |
| 13 | [Combined path](../tests/__engine__/vision.py) fetches mutable shards from a separate worker, collates repeated turns and a crop, distributes the batch and reuses it. | Alias repeated mutable fetch results before collation. |

We applied each of these 24 faulty edits separately to the Golden answer.
The corresponding check rejected each edit. These diagnostic runs do not
contribute to the score.

## Traffic and memory

- The live rollout returns 800,828 logical bytes from six windows carrying
  272,412 bytes. A replacement after the first window fails cleanly and
  a new request succeeds.
- The delta scenario sends 279,832 image bytes across two remote nodes.
  A partial change sends 25,880 bytes. Changing the source and shape while
  preserving layout and content sends zero image bytes.
- [Large worker replay](replay_large.py) requests 192, 128 and 192 MiB of
  BF16 data with the first image repeated. The 512 MiB output uses 320 MiB
  of payload in two windows, saving 37.5%. The stale continuation fails and
  the next batch matches the new data.
- [Large actor replay](replay_actor.py) places four ranks on two simulated
  nodes. They see two distinct mappings of a 64 MiB BF16 image, totaling
  128 MiB of current output for 256 MiB of logical inputs. The three turns
  send 64 MiB, 4 KiB and zero image bytes. This measures the current image
  mappings only. Source data, prior cached batches and staging can raise
  peak memory use.

Payload counts exclude control messages. All data are synthetic. Local
calibration used Linux, Python 3.12, CPU PyTorch 2.4.0, NumPy 1.26.4,
aiohttp 3.11.12 and RewardKit 0.2.3. The verifier restored two checksummed
modules and ran the checks under an unprivileged account. We checked
Harbor 0.23.0 configuration and preflight locally. Docker image builds
and a hosted Harbor run remain unverified. HTTP, shared memory and Gloo
ran on one host. Native RDMA completion was simulated. These measurements
do not establish multi-host bandwidth or training step speedup.

## Pilot

A transfer-only pilot scored three earlier attempts at 15, 13 and 13 out
of 16. Review identified two verifier errors. An expiry callback losing
a race with an ACK could safely report false. Scripted local files also
needed mode 0600 to match the service. Correcting both issues gave all
three unchanged attempts 16/16 on three evaluations each. We kept the
corrected checks and added the separate training workload before starting
three new sessions. Only the new task contributes to the table above.
