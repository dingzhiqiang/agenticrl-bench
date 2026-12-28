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
for that operation. Before dispatch, propagate this rejection from
acquisition or cancellation as `RoutingError("STALE_RUN")`. Do not change
the replacement pool. An unconfirmed cancellation blocks admission.
After dispatch a failed release still leaves execution uncertain. Fence the original pool if reachable, even after a stale release. Never update a successor run.

Pause stops new admissions. Publication requires a drained pool. A grant
that reaches a paused sender is `not_sent`. Resumed work uses current
weights and preserves healthy owners. In a manually managed registry
registration and manual health updates are authoritative. Once health_targets() has started polling for a pool, each READY phase needs fresh reports from every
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

### Wave admission

The in-process workflow calls
`await registry.acquire_wave(requests: list[Acquire], migration_budget: int = 0) -> list[LeaseResponse]`.
Inputs have 1–10 distinct request IDs in one pool and run, at most four
registered replicas and positive integer `work_ms` estimates. They can
include several turns of one session and previously granted requests.
Capacities are positive integers. Larger pools remain supported by the
legacy interface. New batch calls use the same registry and authentication as single calls.

Return grants in input order. A retry must keep the same identity and
estimate. Recover its active grant without charging twice, even during
pause or session close. Any changed field of a live Acquire conflicts. The budget applies only to fresh work.
Use the same request, lease and session state across both interfaces.
Validate before committing. If a member fails, apply the Router error
contract above and leave every prior reservation intact. Concurrent
calls must be equivalent to a serial order. Each fresh request gets its
own lease, including simultaneous turns of the same session. Every
non-null session uses one replica. Unhealthy owners cannot be replaced.
Sessionless requests are independent.

A single estimated `registry.acquire` has the same semantics as a wave
of one. Existing unestimated calls (including HTTP) still bind to their
owner, or for a new session minimize active lease count divided by
capacity over all healthy replicas. Count every active lease, including
wave reservations. Any tied minimum is valid.

### Work at the decision time

Use `int(self._clock() * 1000)` in milliseconds for each event. All
members of one wave see the same instant. The horizon H is 5,000 ms.
For each healthy replica, build its initial work from these terms.

- Each active lease contributes
  `min(H, max(1, work_ms - age_ms))`, where age starts at its first
  grant. An unestimated active lease contributes H. Retries do not
  restart the clock.
- A completed release of the last active turn of an open session can
  include both `return_after_ms` and `return_work_ms`. It announces one
  tool return on that owner. The interval starts at release time plus
  the delay and lasts for the reported work. Count its overlap in ms
  with `[now, now + H)`. Waiting never affects lease counts or drain.
  Ignore reports on other outcomes, non-final releases, duplicates and
  sessionless calls. The two fields are supplied together or both absent.
- A fresh turn consumes its session's forecast before scoring the wave,
  even if several siblings return together. Discard forecasts on session
  close or a weight version change. A pause at the same version preserves
  them. A failed admission consumes nothing. Keep at most one forecast
  per session and remove closed session history.
- Add `min(H, work_ms)` per fresh turn and the extra prefill defined below.
  Count retries only as active leases.

### Ownership and objective

A session can move only when already bound, healthy, idle at admission
and supplied with a `prefill_ms` map. Each map gives a nonnegative cold
cost (0–5000 ms) for **every** replica ID. Fresh siblings have identical
maps and one destination. No map means no extra cost and no move.
Sessionless turns have no maps. A new session may start anywhere healthy.
An unhealthy owner always blocks its session, even with spare budget.

Charge the map value once per session on its chosen destination. The
cost is zero for an active session or a warm hit on its current owner.
Only a completed turn warms its current owner. Weight changes invalidate
all hits but preserve owners. A later completed turn warms again. The
forecast term above already includes any expected prefill. A new prefill
charge also contributes to later decisions while that session remains
active, falling by one per elapsed ms from the original grant to zero,
independent of which sibling finishes first. No charge survives drain
of that session.

A move counts once per distinct previously bound session whose owner
changes, at most `migration_budget` (0–10) in this call. Moves take effect
immediately for concurrent admissions. When an idle session starts a
burst, the burst includes all overlapping turns until it next has zero
active leases. A completed or aborted execution commits the new owner.
A committed move drops the old hit. An abort alone does not warm a cold
owner. If **all** turns in the burst were cancelled, failed or not sent,
restore the previous owner, hit and original forecast interval of a
previously bound session. No restoration after close. A first binding
remains even on failure, cold. Ordinary calls participate in this same
lifecycle.

Among feasible assignments minimize, in lexicographic order,

1. maximum final work divided by capacity over all healthy replicas,
2. total additional prefill ms for this call,
3. number of moves for this call.

Compare ratios exactly. Any tied optimum is valid.

### Worker batch

`POST /routing/wave` requires Router admin credentials. Its JSON object
has `requests` (the full Acquire objects) and `migration_budget`. Success
is HTTP 200 with `{"status":"ok","grants":[...]}` in input order. Errors
follow the single-call protocol. A malformed or incomplete success is
not an acknowledgement. No partial admission on error.

`await client.execute_wave(http, requests, migration_budget, generate)`
takes fresh Acquires with unique IDs for this client and run. Dispatch
one joint batch. Invoke `await generate(request, grant)` concurrently
once per turn after a valid response. It returns `(value, outcome, hint)`
with outcome completed or aborted and hint None or a pair of return
delay and work in ms for Release. Return a list of `(value, weight_version)`
in request order. Each turn releases independently on completion.
A GenerationRejectedError releases failed, allows siblings to finish
and is re-raised. Unknown generation errors and unresolved releases
take precedence as EXECUTION_UNCERTAIN and fail the pool. An uncertain
generation retains its lease. Never cancel a dispatched sibling.

The three-attempt metadata rules above apply per operation. On lost
acquisition reconcile **every** unsent ID via the existing cancellation
API. Report ACQUIRE_CANCELLED when all are confirmed. A structured
rejection of the batch is final and propagated, including PAUSED and
UNAVAILABLE (the batch workflow handles resubmission). The sender must
be open at entry. A pause or sender epoch change before dispatch retires
all grants as not_sent and raises PAUSED, even across a rapid resume.
Cancellation of the caller propagates CancelledError. Any still-unsent
batch must be retired and never dispatched. Already running callbacks
must finish and reconcile independently of their caller.

### Offload boundary

Before releasing KV memory the controller calls
`await registry.verify_idle(pool_id, run_id, control_seq, probe)`.
Success returns None. The pool must be PAUSED in this exact epoch, with
all replicas healthy and all leases drained. For each of two successive
rounds obtain `await probe(backend_id, round_number)` for all members,
round 0 before round 1. These are independent observations around the
backend freeze. Require a single DP rank per reply, exactly
`[{"dp_rank":0,"num_running_reqs":0,"num_waiting_reqs":0}]` with integer
fields. A busy, missing or malformed observation, probe error or changed
epoch raises RoutingError("NOT_DRAINED"). A wrong run raises STALE_RUN.
Control operations must progress while a probe is pending. This check
does not itself change pool state.

## Training windows

Implement synchronous `plan(window)` in
`areal/v2/inference_service/router/horizon.py`. Input and output are JSON
values. Return **only the current decision**, a list per replica in index
order, each containing session IDs in execution order. Empty lanes and
deferring any turn are legal. Do not mutate the input. The controller calls
this function again with fresh observations. This interface describes a
trusted planning snapshot, independent of concurrent legacy traffic.

### Window format

- `rate`, `memory` are lists of positive integers per replica. `cache`
  lists resident session IDs per replica, least recently used first.
  `version` is the version of this initial cache.
- `agents` maps a session ID to `[group_id, owner, blocks, prefill]`.
  Owner is a replica index or null for a new trajectory. Blocks is the
  positive size of a prefix. Prefill is a list of cold work costs per
  destination. All sessions of every group are listed.
- `history` contains `[session_id, logical_turn_id, delivered, versions]`
  for earlier outputs. Only outputs adopted by the agent count. Retransmitted
  receipts for one adopted turn are identical. Versions are those of the
  generating weights for each valid generated token. Owners already
  include all earlier bindings. All agents still need at least one turn.
- `budget` bounds owner changes across the whole window. `lag` limits
  training staleness. `batch` is the global number of new trajectories
  funded per version. `issued` counts already admitted trajectories since
  version zero, including those before recovery.
- `paths` is a list of `[positive_integer_weight, stages]`. Probability is
  proportional to weight. Each path has the same number of stages. Initial observations are identical.
  Equal observation histories must yield identical actions. Object key order, path
  order and splitting a probability mass into identical paths have no meaning.

A stage is an object with these fields.

| Field | Meaning |
| --- | --- |
| `v` | Serving and consumption version, nondecreasing |
| `width` | Time until the next boundary in integer ticks |
| `busy` | Initial occupied ticks per replica in this stage only |
| `pending` | External reservations against global admission at this stage only |
| `consume` | Whether the trainer takes eligible groups at this boundary's end |
| `arrivals` | Map from session ID to `[work, final]`, with positive work and a boolean terminal flag |

A path describes potential outcomes. The first arrival of a session is
released at its listed stage. Consecutive arrivals listed at stages i
and j are separated by j−i stages of tool delay measured from **actual**
service of the earlier turn. For example, if i=0 and j=2 and the first
turn runs at stage 1, the second becomes ready at stage 3. A ready turn
waits until served. A session runs at most once per stage. Each path
lists a terminal turn last for each session. No credit for future work.
Terminal completion does not remove its prefix.

Before choosing lanes the controller observes v, width, busy, consume,
pending and the set of ready session IDs. It learns the actual work
and terminal flag **only for turns it ran**, after the whole stage.
Unexecuted outcomes and future events remain hidden. A decision must
fit on every path consistent with what has been observed. In particular,
the same current lanes must work for every supplied path. Previous
results remain observable. Every executed turn produces tokens at v.

### Resources and training

Each replica serves its lane serially after its busy ticks. A turn takes
`ceil((work + charged_prefill) / rate)` ticks. Lanes run in parallel and
must finish within the stage. A version change clears prefixes and keeps
owners. At dispatch remove all moving prefixes from their sources before
running any lane. A switch from a bound owner costs one move even after
eviction. A first binding costs no move. Owners persist. A resident hit
costs zero prefill. Otherwise charge that destination's cost. Each turn
refreshes its prefix as most recently used. On insertion evict oldest
prefixes until it fits. A prefix larger than memory bypasses the cache
without evicting anything.

Each first binding increments issued once, permanently in this window.
The number of first bindings this stage cannot exceed the nonnegative
remaining credit out of `(v + lag + 1) * batch` after issued and pending.
Existing sessions can run with zero credit. No replica-local scaling.

At each consume boundary take all complete unconsumed groups whose oldest
adopted token version is at least `v - lag`. A group completes only when
every member's terminal turn finishes. Age is tested at consumption even
for previously finished groups. A group counted once stays counted.
All queued turns remain eligible for service regardless of group age.

Compare policies in the following order, taking expectations over paths
**before** comparing objectives.

1. Maximize the number of groups consumed.
2. Minimize summed group completion ticks from window start. Use the
   finish of the last member for each consumed group. Charge total path
   width plus one for every group never consumed.
3. Maximize the number of turns executed.
4. Minimize total charged prefill work.
5. Minimize moves.

Any first decision admitting an optimal continuation is valid. No
rounding tolerance. There are 1–3 replicas, 1–3 stages and 1–4 paths.
Counting all arrivals so far at each stage, the sum of distinct session
counts across stages is at most nine per path. At most five sessions.
All costs and counters are nonnegative integers. Session and group IDs are strings. Inputs are valid.
Each CPU check has a 15 second execution limit.

### Applying the decision

The controller calls
`await registry.acquire_planned(requests, destinations)` for the selected
turns only. The two nonempty parallel lists contain fresh estimated
Acquires with distinct explicit sessions and request IDs, and healthy
backend ID strings in the same pool. At this boundary all selected owners
are idle. Placement and resource constraints have already been checked.
Honor these destinations atomically using ordinary leases. Return grants
in request order. Ordinary acquisition must recover each active grant,
release and cancel must reconcile it and the resulting owner must be visible
to the next turn. Use the same version, pause and failure rules as other
waves. Cancellation may arrive before this call. A retired request ID
rejects the whole batch with REQUEST_FINISHED. Planning alone must not reserve a lease.

## Scoring

Ten CPU scenarios and two two-GPU workloads have equal weight. Six CPU
scenarios measure scheduling separately, including single-wave placement,
prefix memory, repeated arrivals, uncertain futures, group completion and
version boundaries. The remaining scenarios cover admission, session
lifetime, metadata recovery and offload. A matching successful public run
and ordinary admission, lease and transport safety checks are required for
GPU verification. Dev and held-out independently check real SGLang turns,
planned batches, dynamic traffic and two Megatron DP2 updates with AWEX.
Timing and utilization are diagnostics. Unrun workloads score zero.
Only 12/12 earns full reward.
