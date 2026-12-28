"""A point is earned by a complete scenario. Keep individual verdicts."""

GROUPS = {
    "admission": ("capacity_under_concurrency",),
    "session_lifetime": (
        "session_affinity",
        "binding_lifecycle",
        "workflow_isolation",
        "proxy_delivery",
    ),
    "joint_placement": (
        "joint_partition",
        "heterogeneous_rates",
        "session_constraints",
    ),
    "prefill_tradeoff": ("budgeted_moves",),
    "tool_returns": (
        "elapsed_work",
        "return_window",
        "synchronized_returns",
        "continuous_arrivals",
        "returning_agents",
    ),
    "overlapping_moves": (
        "sibling_release",
        "overlapping_moves",
        "concurrent_publication",
    ),
    "cache_publication": ("publication_history", "cache_epoch", "atomic_recovery"),
    "lost_metadata": ("metadata_retries", "cancel_without_reply", "lost_wave"),
    "dispatch_safety": (
        "generation_transport",
        "generation_outcomes",
        "owner_outage_isolation",
        "shared_pool_probes",
        "dispatch_races",
    ),
    "drain_and_resume": ("weight_publication", "resume_health_sweep", "drain_boundary"),
}

# Ordinary dispatch must be safe before the GPU verifier invokes the submission.
SAFETY = (
    "capacity_under_concurrency",
    "session_affinity",
    "binding_lifecycle",
    "metadata_retries",
    "cancel_without_reply",
    "generation_transport",
    "generation_outcomes",
)
