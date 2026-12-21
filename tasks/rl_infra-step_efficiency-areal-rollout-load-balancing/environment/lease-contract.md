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
