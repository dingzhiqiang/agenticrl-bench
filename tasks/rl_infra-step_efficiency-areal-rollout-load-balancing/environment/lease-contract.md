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
After dispatch a failed release still leaves execution uncertain.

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

Compare ratios exactly. Any tied optimum is valid. For example, two
equal unit-rate replicas start with loads 10 and 0. Two distinct warm
sessions on the first each return for 6 ms. Moving either costs 4 ms.
With two moves allowed the best peak is 16, achievable by moving either
one. Moving both gives 20 and staying gives 22.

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

### Scoring

The ten CPU scenarios cover ordinary admission, session and workflow
lifetime, joint placement, migration, continuous arrivals, overlapping
bursts, cache epochs, lost replies, outages and publication. Both GPU
points require a successful matching public run and safe ordinary
admission, session and dispatch checks. Each verifier workload requires
optimal live placement, exact execution and two training updates.
Unrun checks count as zero. Score is passes divided by 12.
