# RTensor worker and actor contract

## Batch and wire format

- The actor calls `await fetch(session, node_addr, ids)` for one group of
  1 to `MAX_SHARDS` nonempty string IDs. The service accepts only unique
  IDs. Use first occurrence order. Return a CPU tensor per original
  position. Repeated IDs must have independent mutable storage.
- `await fetch_many(session, refs)` accepts interleaved `(node_addr, id)`
  pairs. An empty request returns an empty list. The same ID on different
  workers denotes different data. Contact independent workers concurrently.
  Each worker contributes one logical fetch with at most `MAX_SHARDS`
  original positions. Fail the batch on any error. Cancel and drain unfinished
  sibling coroutines before returning the original failure or cancellation.
- Use the supplied aiohttp session, address helpers and mode selection.
  POST JSON to `http://<node_addr>/data/rdma/resolve` and `.../release`
  with `AUTH_HEADER: job_token()`, no redirects and finite timeouts.
  HTTP carries metadata only. The service token and source files must
  stay private. The caller owns the session.
- Resolve sends `shard_ids`, `mode`, byte `offset` (initially zero) and
  `capacity` (the import buffer size). A 200 response is a WindowOffer
  with matching `ids`, `mode`, `offset`, a fresh lease (32 lowercase hex
  digits), and ordered `specs` of `[dtype_name, shape]` pairs. Tensors
  are consecutive logical row-major bytes with no alignment padding.
  A window may split any element. Accept shorter positive windows.
  A batch with zero total bytes still has one offer and release.
- The worker adds a vector `versions` from the same snapshot as the
  tensors. Each entry is a nonempty string. A legacy reply may omit
  it only if the entire group fits in that reply. Subsequent resolves
  must include the initial vector as `versions`. Reject changed versions
  or specs, including changes to a shard already fully read. Never
  restart at offset zero or return a partial result.
- Validate before allocating tensors or reading bytes. Use only `DTYPES`
  and shapes with at most 64 nonnegative integer dimensions below 2^63.
  Check both unique bytes and expanded output against `MAX_BATCH_BYTES`
  per worker. Exceeding either raises MemoryError. Length cannot exceed
  remaining bytes or requested capacity. Zero is valid only for an empty
  batch. Nonempty windows have unsigned 32-bit CRC32 over exactly those
  bytes. RDMA also requires a positive 64-bit address whose exclusive
  end is below 2^64 and an endpoint on the original peer, port 1–65535.
  Booleans are not integers on the wire. Reject descriptor errors with
  RTensorTransportUnavailableError. Never acknowledge a mismatched
  identity (mode, ordered IDs, offset or lease format).
- A 503 with Retry-After: 0 means busy, with no lease created. Retry
  the same request at most twice (three attempts total per offset),
  yielding between attempts. Other resolve failures, including 409
  and unmarked 503, are terminal and raise
  RTensorTransportUnavailableError. Do not retry a read. Release sends
  only `{"lease": <id>}`. HTTP 200 confirms release. Retry lost or
  non-200 release replies twice at most, with the same lease. Count
  exhausted acknowledgements once via `runtime.record("ack_lost", 0)`.
  A completed and verified read remains valid if its acknowledgement
  was lost. Never fetch its bytes again.

## Memory and liveness

- Keep the supplied `SlotPool`, `RegisteredBuffer`, `_shm_path` and `_consume`
  boundaries. The harness substitutes RegisteredBuffer at construction
  and can set runtime.admission to smaller threading.BoundedSemaphores.
  Use one read per nonempty window. Treat the session as an aiohttp
  client, including its asynchronous POST context manager.
- The control service obtains an immutable list of tensors and their
  versions per resolve. It calls the thread-safe
  `RTensorExportManager.offer(tensors, mode, offset, capacity)` and
  attaches IDs and versions itself. Produce the largest valid window
  bounded by both the requested capacity and the producer's
  `self.rdma.capacity` (also used for SHM). Reject invalid offset or
  capacity with ValueError. Supported inputs are strided CPU tensors
  of the declared types, including scalars, transposes and empty tensors.
  Reject conjugate or negative views and unsupported inputs with
  RTensorTransportUnavailableError. Do not stage a full oversized
  tensor or serialize a batch. Keep temporary packing bounded by the
  window size apart from metadata and final output.
- Each producer has `count` concurrent leases **per mode**. A full
  path immediately raises ExportBusy. SHM uses a private 0600 file
  at `_shm_path(lease)`, read-only on the actor. RDMA uses the supplied
  RegisteredBuffer API. No payload or native registration is needed
  for zero bytes. Roll back partial setup on failure.
- `release(lease, expired=False)` returns true for a live lease and
  repeated successful ACKs (remember the last 1024). Return false for
  unknown or expired IDs. A timer expires each offer after 3 × TIMEOUT_S.
  Expiry and ACK can race. Reclaim each resource once and remove SHM
  files. Before recycling an expired RDMA slot, close its registration.
  If close raises, surface the error and keep that slot unavailable.
  Shutdown must continue cleaning up other leases.
- Release valid identified offers on success and on errors known to
  precede or follow the native read, including invalid metadata and bad
  CRC. A native read that raises has unknown completion. Propagate its
  original error without ACK. If cancellation interrupts a running
  copy, propagate cancellation promptly without ACK even if the copy
  later finishes. The worker expires the lease. Keep the actor's
  admission capacity charged until the copy actually stops.
- Honor `runtime.admission` per mode across simultaneous fetches. A
  permit covers one resolve through its read and ACK attempts. Do not
  hold it while backing off from a busy resolve. A waiting peer in the
  same mode must get a turn before the current batch's next window.
  Cancelled waiters cannot consume a permit. The two paths must make
  progress independently. Keep native I/O and bulk copies off the event
  loop. No busy spinning. Tests use barriers and generous deadlock
  watchdogs. No relative timing or bandwidth threshold is scored.

## Error boundaries

The harness may inject a failed setup, a lost acknowledgement, an
invalid descriptor or a failed native read. Pool exhaustion is reported
synchronously to the producer's RPC thread. A resolve must not wait for
a later release on that thread. Local setup and I/O failures can propagate
their original exceptions. Bad CRC is a transport error. The two actor
entry points run on a shared event loop. The verifier uses regular
aiohttp responses or compatible scripted responses, with the same
authentication and no redirects. In tests with a blocked worker, the
watchdog allows at least two seconds for other unblocked operations.

The supplied Python interfaces are part of the exercise. Keep the
manager's live lease records and expiry timers, including the configured
timer interval. The timer thread can fail to start. An uncertain read
does not entitle the actor to retire the producer's lease. When no native
read was posted, preserve the original setup exception. Leave the worker's
`release` safe for concurrent RPC and timer callbacks. A completed ACK
may be confirmed again even if the expiry callback has already started.

For local tests a scripted session need only provide `post` with the
same asynchronous context manager as aiohttp. Responses expose `status`,
`headers` and `await json()`. The real worker uses HTTP on loopback.

## Distribution to training ranks

The actor fetches independent, mutable tensors. A different boundary starts
after collation. The trainer now holds **immutable** CPU inputs, with repeated
image references and possibly overlapping crops of an image. Each call to
`NodeSharedVisionTransport` distributes a complete collated batch from global
`src_rank` (other ranks pass None) to every member of the supplied Gloo
parent group. Calls are ordered within a group. Ranks can belong to multiple
groups. Membership, source and local node placement need not be contiguous.
Use the supplied group only. No group creation, world synchronization or
out-of-band communication. None means the default group.

- Invoke the supplied `broadcast_container` once per successful call with
  the original keyword arguments. When alias preservation is off, the
  backend is not Gloo, or no tensor qualifies, delegate the original batch
  unchanged. These calls do not affect the vision cache. Otherwise the
  callback carries the ordinary batch with lightweight placeholders for
  vision inputs. Its result supplies tokens, grids and other ordinary data.
  It must never carry pixels or a reference to their storage.
- Eligible tensors are nonempty, strided, non-grad FP16, BF16, FP32 or
  FP64 CPU tensors nested under any string key beginning with
  `multi_modal_input`. Support plain dicts, lists, tuples and namedtuples.
  Preserve structure, dtype, bit patterns, shape, element strides, repeated
  object identity, and relative offsets within each shared source storage.
  Distinct storages remain distinct even when equal. The input has no
  negative/conjugate views or mixed dtypes within a storage. Ordinary tensors
  use disjoint storage. Inputs can include transposes, sparse crops, scalars
  and broadcast strides. Expanded views can represent billions of elements
  from a few KiB. Never enumerate or materialize such logical repetitions.
- Each node must hold one shared file-backed copy of each eligible storage,
  including on the source node. Use private 0600 files under the local
  `directory` on each rank. Only basenames are portable within a node.
  Different nodes may have different mounts. Return tensors backed directly
  by shared mappings. All ranks on one node must see the same bytes at the
  same file offsets, distinct nodes must be independent. Map only the span
  from the first through last referenced byte of each storage with at most
  4096 extra bytes per storage. Zero gaps. Remove names before returning.
  Retained results must survive cache eviction, source mutation and future
  calls. The caller will never mutate the returned vision tensors.
- Number distinct storages in first encounter order, traversing containers
  in iteration order. For each storage its wire stream is the union of the
  referenced bytes in increasing storage address order, without holes or
  duplicates. Its layout is the dtype, span length and set of referenced
  byte positions relative to the start of the span. The stream is divided
  into consecutive BLOCK_BYTES chunks with a possibly short last chunk.
  A node can reuse a chunk only in the same storage slot with the same
  layout and bit-identical chunk in its immediately preceding successful
  vision batch for this group. Reuse is mandatory, including across changes
  of source rank. A rank calling `invalidate(group)` locally discards its
  cache. On the next call its **whole node** is cold. Other nodes keep
  their own hits. Cache at most the last successful vision batch per group.
- Each remote node receives exactly one copy of the missing bytes from
  the source. No local pixel messages. Send missing chunks in storage and
  stream order, concatenated and split into the fewest messages of at most
  MESSAGE_BYTES per destination. Use contiguous one-dimensional CPU uint8
  tensors via torch.distributed send/recv or isend/irecv, with global peers.
  Only metadata may use all_gather_object, broadcast_object_list or the
  callback. A barrier in the parent group is allowed. No other collectives
  or data channels. Never send unused storage bytes, even as padding.
- Validate all participants' backing stores before the first payload. A
  private mount, a same-sized unrelated file or a local mapping setup
  failure must fail the whole call before any pixel traffic. Receivers
  cannot create missing files or trust a path alone. Use the same open
  file description for validation and mapping. A payload may also arrive
  with a bit flip on any one receive. All ranks must finish the scheduled
  traffic, reject the whole batch and raise RuntimeError. For either
  failure leave no new names or retained failed mappings, preserve the
  previous successful cache and allow another call on the same group.
  No internal retry or fallback. The harness does not kill ranks or inject
  Gloo connection failures. Keep existing caller-owned files intact.
