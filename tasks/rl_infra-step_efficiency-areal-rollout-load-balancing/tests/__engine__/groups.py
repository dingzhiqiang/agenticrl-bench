"""A point is earned by a complete scenario. Keep individual verdicts."""

SCHEDULING = (
    "joint_placement",
    "prefix_pressure",
    "tool_barrier",
    "tool_uncertainty",
    "group_tails",
    "consumption_age",
)
GROUPS = {
    "admission": (
        "capacity_under_concurrency",
        "session_affinity",
        "binding_lifecycle",
    ),
    "session_lifetime": (
        "workflow_isolation",
        "proxy_delivery",
        "generation_transport",
        "generation_outcomes",
    ),
    "joint_placement": (
        "joint_partition",
        "heterogeneous_rates",
        "session_constraints",
        "budgeted_moves",
    ),
    "prefix_pressure": ("prefix_pressure",),
    "tool_barrier": (
        "tool_barrier",
        "elapsed_work",
        "return_window",
        "synchronized_returns",
        "continuous_arrivals",
        "returning_agents",
    ),
    "tool_uncertainty": ("tool_uncertainty",),
    "group_tails": ("group_tails",),
    "consumption_age": ("consumption_age",),
    "dispatch_safety": (
        "metadata_retries",
        "cancel_without_reply",
        "lost_wave",
        "dispatch_races",
        "owner_outage_isolation",
        "shared_pool_probes",
        "planned_delivery",
        "sibling_release",
        "overlapping_moves",
    ),
    "drain_and_resume": (
        "weight_publication",
        "resume_health_sweep",
        "drain_boundary",
        "publication_history",
        "cache_epoch",
        "atomic_recovery",
        "concurrent_publication",
    ),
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
