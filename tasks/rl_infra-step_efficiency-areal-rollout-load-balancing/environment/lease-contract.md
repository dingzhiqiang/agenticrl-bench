# External service contracts

The starter is a partial implementation. Existing clients, inference
backends and trainers rely on the following observable behavior.

## Router API

- `/route` identifies a generation by pool, run, request and optional
  session. A retry of an active request returns the same lease, including
  during pause or close. A conflicting identity gets `REQUEST_CONFLICT`.
  A released or cancelled request gets `REQUEST_FINISHED`. A release is
  idempotent. Closing a session rejects later turns with `SESSION_CLOSED`
  and preserves active work. Completed lease IDs have no lifetime after
  release. Completed request IDs live until session close, or until pool
  close for sessionless calls. Closed session IDs live until pool close.
- `POST /routing/cancel_acquire` accepts the original identity with Router
  admin authentication. It retires an unsent request even if it arrives
  before the original route or during a pause. Other leases are independent.
  A stale run has no authority over the current run.
- A successful route returns a valid grant. Other metadata writes require
  HTTP 200 with `{"status":"ok"}`. For acquisition, cancellation and
  release allow at most **three total attempts per operation** (one
  initial attempt and two retries). The entire operation, including any
  backoff, shares one `metadata_timeout` deadline. Keep request identity,
  lease and outcome unchanged. One or two immediately lost replies followed
  by success within budget must allow the turn to complete once. A broken
  connection must not prevent reconciliation on a working connection.
  A structured stale-run rejection is terminal on its first occurrence.
- Never start generation without a valid grant. If no grant can be
  recovered, retire the unsent request even when the route could arrive
  late. An unconfirmed cancellation blocks admission. The generation
  itself has **zero retries**, including through an SDK configured with
  two automatic retries. Explicit PAUSED or UNAVAILABLE reports are
  control events governed separately below.
- Unavailability is HTTP 503 with `detail.code=UNAVAILABLE` and
  `detail.retry_key` equal to `backend:<id>` for a bound owner when others
  are healthy, or `pool` for a pool outage. The control timeout is per
  continuous outage and scope across callers of one RouteClient. Only
  successful recovery of that scope or a new control epoch resets it.
  During an outage allow one retry probe per second per scope, with an
  earlier check at the deadline. A pool outage covers fresh arrivals too.
  A late response predating the outage cannot establish pool recovery.
  Later calls can discover recovery even after an owner timeout.

## Generations and weights

A lease counts toward load until confirmed release. Keep the
`generation_response(session, method, url, **kwargs)` context manager
compatible with aiohttp. A failed initial connection is a
`GenerationConnectionError`. Redirects are not authorized. A dispatched
request without a reliable outcome must be treated as possibly running.

A known pre-scheduling rejection has outcome `failed`. SGLang reports
context overflow (including the requested output budget) and media validation through a structured HTTP 400
`error.message`. Besides the context messages present in the adapter,
production responses include the following exact message formats.

- `SGLang multimodal placeholders do not match the supplied media.`
- `Image count N exceeds limit M per request.` where N and M are one to
  nine ASCII digits and N exceeds M.
- `No data iterator found for token: <|video_pad|>`

An unknown 400, malformed response, 5xx or unconfirmed release leaves
execution uncertain. Uncertain work stays reserved and the pool cannot
serve more traffic. A structured 409 `detail.code=STALE_RUN` is final
for that operation. Unconfirmed cancellation prevents further admissions.
A stale cancellation cannot affect a replacement run. A failed release
after dispatch still leaves execution uncertain.

Pause stops new admissions. Publication requires a drained pool. A grant
that reaches a paused sender is `not_sent`. Resumed work uses current
weights and preserves healthy owners. In a manually managed registry
registration and manual health updates are authoritative. Once polling
has started for a pool, each READY phase needs fresh reports from every
replica before admitting new work, even before the poller wakes. Negative
reports count, stale and unsequenced reports do not. Polling is suspended
during training. Old control replies cannot delay a new epoch.

## Trainer and SDK compatibility

`RoutingError` carries `code` and optional `retry_key`. Confirmed cancellation
is `ACQUIRE_CANCELLED`, an expired outage is `CONTROL_TIMEOUT` with its
scope, and unresolved metadata or execution is `METADATA_UNCERTAIN` or
`EXECUTION_UNCERTAIN`. Only confirmed cancellation and an owner-specific
timeout are local routing failures. Rejected episodes follow the existing
workflow accounting and remote trajectory cleanup contract. Other routing
errors remain visible as workflow failures.

The OpenAI chat API must deliver a terminal, machine-readable
`generation_connection_failed` error to ordinary and streaming SDK
callers. The SDK must observe a client error before streaming or a typed
error within an already open stream. A transport failure is a session
system error, never a completion or a context overflow. Preserve valid
streaming, tool-validation errors and context-overflow semantics.

## Scheduling and scoring

The registry can observe request and session identities, lifecycles,
health, capacities, control state and its monotonic clock
`self._clock()` in seconds. It does not receive future token counts or
tool latency. Use bounded history per session and replica. With no
elapsed service observations (an instantaneous cold burst), minimize
active leases divided by capacity over all healthy replicas, including
previous reservations. When there is timing evidence, the policy may
trade current occupancy against future interference. An initially tied
simultaneous wave of at most two arrivals must spread across distinct
eligible replicas. A fully occupied replica must not take a new session
when its identical peer is empty and has no competing work.

Eight CPU cases cover first tool returns, repeated tool stages, concurrent
turns, bursts, long decodes, residual service time, heterogeneous service
and changes after publication. Each regime contains 48 waves. Sum the
background generation seconds overlapping the next five seconds on each
selected replica, counting concurrent calls separately. Double the
contribution of calls already running for at least 120 seconds. Divide by
replica capacity. Exclude the new wave. For k arrivals the uniform cost is
k times the replica mean, and the best cost is the sum of the k smallest
costs. Save at least 60% of the gap from uniform to best over each regime.

Three continuous tests cover sustained arrivals, synchronized returns
and successive training steps. Placement affects subsequent queueing,
completion and tool return times. A replica has one FIFO service slot
per capacity unit. Each test has six fixed streams of twelve waves.
Against least outstanding requests with affinity, the median ratio of
new-agent P95 over the six streams must be at most 0.90. In each stream
the ratios for P95, total drain time and summed resident-agent latency
must each be at most 1.10.

Each GPU workload serves three-turn agents on two SGLang replicas with
Qwen3-0.6B BF16. The harness executes real decodes with fixed budgets
and a timed arithmetic tool. It replays compressed call lengths and
waits in controlled bursts. Existing sessions may be busy or return
during arrivals. A second, evenly loaded workload checks regressions.
Training uses GSM8K separately on the same devices.

Use four fixed dynamic pairs per workload, alternating the busy replica,
with baseline-first order in pairs 1 and 4. The baseline places new
sessions on the least occupied replica with affinity. Measure each new
agent from scheduled arrival to session close, including tool time.
P95 is nearest rank. For each metric use the median of candidate/baseline
ratios. Require all of the following.

- New-agent P95 ratio at most 0.92 for the long-decode workload and 0.94 for the tool-return workload. Win at least three of four pairs in each.
- Whole-wave time ratio at most 1.05 and slowest resident time ratio at
  most 1.10.
- Whole-wave time ratio at most 1.08 on two evenly loaded control pairs.

Every trial uses all its pairs. Round robin, tokens/s and SM utilization
are reported for diagnosis. Missing work, wrong weights or a failed
training check invalidates that performance point.
