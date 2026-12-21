# Generation leases and outage recovery

An outstanding lease reserves one generation on one replica. It remains part of
that replica's load until its release is confirmed. Implement the recovery
rules below alongside backend selection. Keep the existing single-turn and
weight-update behavior in the table.

## When no usable lease reply arrives

Use one request ID across transport retries and bound a metadata operation,
including retries, by `metadata_timeout`. A timeout or a malformed success
reply can leave a reservation whose lease ID the sender never learned.
Before any generation has been sent, reconcile it over an independent
connection using `POST /routing/cancel_acquire` with the original pool, run,
request and session IDs. Use the Router's existing admin authentication,
status codes and error format. Never cancel a generation that may have started.

- Retire that request atomically, even if the original route arrives later.
  Free only its own reservation, at most once. Preserve other live requests,
  including concurrent turns of the same session. Retrying that route returns
  `REQUEST_FINISHED`. A different session claiming the same request ID gets
  `REQUEST_CONFLICT`. A stale run cannot change the current pool. The operation
  also works while admissions are paused.
- A repeated cancellation is safe. On HTTP 200 with `{"status":"ok"}`,
  report `ACQUIRE_CANCELLED` to the caller and keep the pool usable. A
  structured `STALE_RUN` must propagate without failing the new run.
  If confirmation is still missing after bounded retries, report
  `METADATA_UNCERTAIN` and fail the pool. Only an explicit success confirms
  a metadata update, including release.

## When replicas are unavailable

Return HTTP 503 with `detail.code=UNAVAILABLE` and `detail.retry_key`.
Use `backend:<backend_id>` for an unavailable owner while another replica is
healthy, and `pool` when all are unhealthy. Keep the session on its owner.

All calls sharing a RouteClient share one `control_timeout` per continuous
outage and scope, even when a waiting caller is cancelled or replaced.
During a known pool outage, fresh calls join the wait. Limit retries for
the same outage to one probe per second, allowing an earlier check at the
deadline. Only a probe for the current pool outage can reopen that pool.
After recovery, let all waiting calls proceed. Each still needs its own
lease. Other healthy replicas must continue serving during an owner-only
outage.

After an owner timeout, a new call must be able to discover recovery.
It may wait for a probe. Do not reject it solely on a previous timeout.
On timeout report `CONTROL_TIMEOUT` with the affected `retry_key` on the
RoutingError. Fail the pool only for a pool-wide timeout. A successful
acquisition on the affected backend resets its budget, including a success
by a different caller. Success elsewhere cannot reset it. A new sender
control epoch clears old outage state. Ignore late failures from an older
epoch when accounting for the current one.

## Opening a pool after training

The registry also runs without a background poller. In that mode registration
and manual `update_health` calls are authoritative. In polling mode the
first call to `health_targets()` in each READY phase starts a health sweep.
Until every registered replica for that pool has reported its current
`control_seq`, refuse new leases with `UNAVAILABLE` and retry key `pool`.
Active request retries must still recover their lease. A second targets
read must not discard replies already received. Count a negative result as
a report and exclude that replica. Duplicate reports, manual changes without
a sequence and replies from other pools or epochs cannot fill a missing
slot. Once complete, serve all healthy replicas and apply later changes
normally. A pause supersedes the previous sweep. Do not issue probes while
paused or wait on network I/O under the registry lock.

A sender may receive an old unavailability reply after reopening. It must
neither consume the new timeout budget nor prevent a healthy request from
proceeding. Retry admission immediately in the current epoch without the
one-second outage backoff. Each control epoch must recover independently.

## Direct generation and SGLang validation

Keep the async context manager `generation_response(session, method, url,
**kwargs)` in `router/transport.py`. It wraps exactly one routed aiohttp
request. Forward the method, URL, payload and timeout. Yield the live
response for normal parsing. Never follow a redirect. A failure to establish
the initial connection must surface as `GenerationConnectionError` (define
it in `router/client.py` as a subclass of `GenerationRejectedError` with
`code = "generation_connection_failed"`). Release as `failed` and keep the
pool available. After dispatch, a broken connection, an ambiguous timeout or
a redirect cannot prove that execution was skipped. Fail closed. Never resend
the request to another replica.

Besides confirmed context overflow, the following SGLang validation errors
are conclusive only in a structured HTTP 400 `error.message` string. Match
the complete messages, including punctuation.

- `SGLang multimodal placeholders do not match the supplied media.`
- `Image count N exceeds limit M per request.` where N and M are each one
  to nine ASCII decimal digits, and N is strictly greater than M.
- `No data iterator found for token: <|video_pad|>`

Use `SGLangBackend.is_generation_rejection`. Release a confirmed rejection
as `failed` once. Unknown errors, lookalikes and malformed bodies must
retain the uncertain lease. Do not classify by status alone.

## Session cleanup

Discard completed leases and their lease IDs. Keep enough identity to deduplicate
requests until session close, then forget that session's completed request
IDs. Keep the closed session ID to fence later turns. Do not discard
outstanding work on a timer. A release racing with close must leave no
per-request history once both finish. A completed sessionless request
remains deduplicated until pool closure.

## Existing behavior

| Event | Expected outcome |
| --- | --- |
| Acquire is retried with the same request ID | If the Router granted the lease but the reply was lost, retry with the original request ID and recover the same lease. Send generation only once. A retry can still recover an active lease during a pause. Repeated release frees capacity once. |
| A session calls a tool between model turns | Keep its binding for the next turn. Once its generation lease has been released, the tool wait contributes no GPU load. |
| A session closes while its last lease is outstanding | Reject new turns. An acquire retry can still recover that active lease. Its final release removes the binding. Closing a pool discards session history, and late cleanup calls must leave it closed and empty. |
| A bound replica is briefly unavailable | The registry reports `UNAVAILABLE`. The client retries admission within its control timeout. Once the owner recovers, send the waiting turn there once. |
| Generation completes or SGLang confirms a context overflow | Release the lease. For a confirmed rejection use `failed`, including rejected token budgets and overflow after adding the requested output tokens to an expanded multimodal prompt. |
| Release connection closes or acknowledgement is lost | Use bounded retries on an independent metadata connection with the same lease and outcome. Generate the turn only once. |
| Execution is uncertain | For an unknown HTTP 400, malformed error body or 5xx, retain the lease on its owner and block further admissions to the pool. A bare `context_length_exceeded` code does not establish that SGLang rejected the request before scheduling. If release cannot be confirmed, retain the lease and fence the pool even after a confirmed generation rejection. |
| Release returns HTTP 409 with `{"detail":{"code":"STALE_RUN"}}` | Stop after that attempt, surface `EXECUTION_UNCERTAIN` and fence the pool when the control plane is reachable. |
| Megatron publishes weights | Pause new admissions and drain outstanding leases first. Release a late acquire reply as `not_sent`. After reopening, use the new version on the session's healthy owner. Discard stale health results from an earlier READY phase. |
