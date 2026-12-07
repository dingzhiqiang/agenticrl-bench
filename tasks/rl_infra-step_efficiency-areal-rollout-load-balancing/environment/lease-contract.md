# Existing generation lease behavior

An outstanding lease reserves one generation on one replica. It remains part of
that replica's load until its release is confirmed. The starter already handles
the following client and Router interactions. Preserve them when changing admission.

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
