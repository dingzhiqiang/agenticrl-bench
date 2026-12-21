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
- Metadata writes are confirmed by HTTP 200 with `{"status":"ok"}`.
  Cancellation and release must remain possible independently of the failed
  route or generation connection. The budget for a metadata operation, including retries, is
  `metadata_timeout`. A failed connection must not prevent reconciliation
  through a working connection. Generation must not start without a valid
  grant. This includes missing, malformed and delayed replies.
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
