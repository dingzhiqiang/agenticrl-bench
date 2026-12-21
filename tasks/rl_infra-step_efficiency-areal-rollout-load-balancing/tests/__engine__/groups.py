"""The public score has five safety checks and eleven scheduling checks."""

SAFETY = {
    "capacity_under_concurrency": ("capacity_under_concurrency",),
    "session_lifetime": ("session_affinity", "binding_lifecycle"),
    "dispatch_safety": (
        "metadata_retries",
        "cancel_without_reply",
        "generation_transport",
        "generation_outcomes",
    ),
    "publication_and_recovery": (
        "owner_outage_isolation",
        "shared_pool_probes",
        "weight_publication",
        "resume_health_sweep",
    ),
    "agent_boundaries": ("workflow_isolation", "proxy_delivery"),
}
