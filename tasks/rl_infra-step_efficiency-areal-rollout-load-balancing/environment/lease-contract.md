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
`await registry.acquire_wave(requests: list[Acquire]) -> list[LeaseResponse]`.
Inputs have 1–10 distinct request IDs in one pool and run, at most four
registered replicas and positive integer `work_ms` estimates. They can
include several turns of one session and previously granted requests.
Capacities are positive integers. Larger pools remain supported by the
legacy interface. No new HTTP endpoint is required.

Return grants in input order. A retry must keep the same identity and
estimate. Recover its active grant without charging twice, even during
pause or session close. A changed estimate on a live ID conflicts.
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
- Add `min(H, work_ms)` for every fresh request to the replica receiving
  it. A returning session's owner is fixed. Count active retries only
  in the initial work.

### Objective

Minimize the maximum of final work divided by capacity over **all healthy
replicas**. Capacity is a service rate, not a lease limit. Compare ratios
exactly. Every feasible allocation attaining the minimum is accepted.
This is a per-wave guarantee. Realized future arrivals and measured GPU
latency do not enter the objective.

For example, with capacities 1 and 2, initial work 4 and 6, and two
independent turns of 5 and 3 ms, assigning 3 to the first and 5 to the
second gives a peak of 7. Assigning both to the second also gives 7.
The other assignments give 9 and 12. Both minima earn full credit.

Five safety groups cover the existing service contract. Eight placement
checks and three multi-wave replays compare actual grants with independently
computed exact optima and check accounting, affinity and lifecycle. Each
check must pass all its inputs. No credit for the smoke test.

Each GPU workload checks a finite, initially empty two-replica wave
against its exact minimum and runs those generations on the assigned
devices. It also checks three-turn agent traffic, work conservation,
lease cleanup, session affinity and two Megatron DP2 training updates
with AWEX publication. The paired long-decode and tool-return replays
report new-agent P95, resident latency, whole-wave time, throughput and
SM utilization. These measurements carry no threshold for correctness.
The public run is a prerequisite. The verifier repeats both workloads on
fresh processes. Score is passes divided by 18. Reward requires all 18.
