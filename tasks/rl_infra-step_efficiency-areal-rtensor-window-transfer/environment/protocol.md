# Compatibility and service limits

## Rollout RPC

Preserve the supplied HTTP API, authentication, timeouts, redirect policy,
native adapter, pool and lease interfaces. Use HTTP only for metadata.
The caller supplies an aiohttp-compatible session and owns retries of
failed batches. Keep original I/O exceptions and cancellation observable.

- `fetch` returns independent mutable CPU tensors in caller order.
  `fetch_many` takes interleaved (address, ID) pairs, possibly empty.
  Concurrently fetch each worker once per batch. Drain cancelled siblings
  before returning. Per worker, 1 to MAX_SHARDS IDs including repetitions.
- Resolve unique IDs in first occurrence order. Offsets start at zero in
  unpadded row-major bytes. Use import capacity in bytes. A successful
  WindowOffer echoes IDs, mode and offset with a fresh 32-character
  lowercase hex lease and [dtype, shape] specs. The service supplies IDs
  and a nonempty string version per shard. Continue with the original
  versions. Only a single-window reply may omit versions. Require one
  snapshot throughout.
- Strided CPU data, DTYPES only, no negative or conjugate views. Wire
  integers exclude booleans. Up to 64 dimensions in [0, 2^63). Check
  MAX_BATCH_BYTES on unique and expanded data before allocation
  (MemoryError). Reject invalid metadata before reading using the transport
  error. Nonempty windows require unsigned CRC32 and for RDMA a positive
  address with exclusive end below 2^64 on the same peer, port 1–65535.
- Offer the largest slice within remaining bytes, requested capacity and
  self.rdma.capacity. Bad offset or capacity raises ValueError. Accept
  shorter progress. Even zero bytes has one offer. One read per nonempty
  window. Three attempts total per offset on 503 with Retry-After 0. All
  other resolve errors are terminal. Three attempts per release including
  lost and non-200 replies. Record exhausted ACKs once as ("ack_lost", 0)
  and keep verified data. Release safe, identified offers only (IDs,
  mode, offset and lease). Never recycle uncertain resources.
- Support count live exports per mode. Saturation immediately raises
  ExportBusy. Expire after 3 × TIMEOUT_S. Release is true for live and
  last 1024 acknowledged leases, false for unknown or expired leases.
  Surface retirement errors. Honor runtime.admission through each window.
  Waiting peers precede continuations and retries. Preserve independent
  progress and event loop responsiveness under contention.

## PPO inputs

Preserve the compactor's token and metadata behavior for right-padded rows.
Vision tensors are immutable nonempty strided CPU floats (16, BF16, 32 or
64 bit, no gradients) under keys starting with `multi_modal_input` in
dict/list/tuple/namedtuple trees. Preserve bits, dtype, shape, strides,
relative offsets, repeated identity and storage relationships throughout.
One dtype per storage. Ordinary and vision data use separate storage.

Distribute from global src_rank in the supplied Gloo parent group only.
Calls are ordered per group. Invoke the ordinary broadcast callback once
with original keywords. Delegate unchanged without vision, alias preservation
or Gloo. File-backed outputs must be shared within each node, private to
the job (0600), validated through the mapped descriptor, and anonymous on
return. Mapping failures and receive corruption abort collectively with
RuntimeError. No retry. Leave the group and previous cache usable.

Order storages by first traversal. Each stream contains the referenced bytes
once in ascending address order. Zero unused gaps. Per node reuse identical
BLOCK_BYTES chunks including tails in the same slot and layout (dtype and
relative referenced positions) from the previous successful vision batch.
Cache only that batch per group. Local invalidate makes that node cold.
Send exactly the missing stream bytes from source once per remote node in
the fewest contiguous 1D uint8 messages up to MESSAGE_BYTES via Gloo
send/recv or isend/irecv. Control only via all_gather_object,
broadcast_object_list, barrier and the callback.

## Resource envelope

Pressure loads use up to four ranks, 32 views, 24 MiB per node and 4 KiB
ordinary data. Retained outputs must survive source changes and eviction.
Charge each live storage span once per node plus up to 4096 bytes overhead.
Identical consecutive slots count once. No full-image temporary copies.
Each rank gets 12 MiB additional anonymous RSS after inputs and warmup.
Allow 16 KiB total control input per distribution (protocol-5 pickle sizes
across ranks), five control operations per rank including the callback,
two on fully resident unchanged images. These limits apply to initial
delivery and warm sources.

On recurring turns, PPO needs the next microbatch within a CPU budget.
Each rank's median process CPU time per distribution including control
must fit **two local full-span copies plus 2 ms**. For sparse spans allow
six copies plus 2 ms. Measure copies via single-thread NumPy copyto on
prefaulted contiguous byte arrays of the same total span. Measure at
least nine turns after warmup. The timed portion has resident layouts
and at most 64 KiB of changed storages by span. Inputs may change in
place between calls. Validate all results. No GPU or native RDMA needed.
