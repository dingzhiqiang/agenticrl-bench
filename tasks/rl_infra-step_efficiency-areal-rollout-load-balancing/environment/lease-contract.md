# Existing generation lease behavior

An outstanding lease reserves one generation on one replica. It remains part of
that replica's load until its release is confirmed. The starter already handles
the following client and Router interactions. Preserve them when changing admission.

| Event | Expected outcome |
| --- | --- |
| Acquire is retried with the same request ID | Return the same active lease, including during a pause. Repeated release frees capacity once. |
| Generation completes or SGLang confirms a context overflow | Release the lease. For a confirmed rejection use `failed`, including when expanding multimodal tokens exceeded the context limit. |
| Release connection closes or acknowledgement is lost | Use bounded retries on an independent metadata connection with the same lease and outcome. Generate the turn only once. |
| Execution is uncertain | For an unknown HTTP 400, malformed error body or 5xx, retain the lease on its owner and block further admissions to the pool. An unrecoverable release acknowledgement has the same effect. |
| Release returns HTTP 409 with `{"detail":{"code":"STALE_RUN"}}` | Stop after that attempt, surface `EXECUTION_UNCERTAIN` and fence the pool when the control plane is reachable. |
| Megatron publishes weights | Pause new admissions and drain outstanding leases first. Release a late acquire reply as `not_sent`. After reopening, use the new version on the session's healthy owner. Discard stale health results from an earlier READY phase. |
