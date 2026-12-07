"""Check that the local CPU routing workspace can execute a basic rollout lease."""

import asyncio

from areal.engine.sglang_remote import SGLangBackend
from areal.v2.inference_service.router.backend import (
    Acquire,
    BackendRegistry,
    BackendSpec,
    RegisterBackends,
    Release,
    SetPoolState,
)


async def smoke():
    assert SGLangBackend.is_generation_rejection(503, "{}") is False
    registry = BackendRegistry()
    identity = {"pool_id": "smoke-pool", "run_id": "smoke-run"}
    await registry.register(
        RegisterBackends(
            **identity,
            backends=[
                BackendSpec(
                    backend_id="one", backend_addr="http://one.invalid", capacity=2
                )
            ],
            weight_version=3,
        )
    )
    await registry.set_state(
        identity["pool_id"],
        SetPoolState(
            run_id=identity["run_id"], control_seq=0, state="READY", weight_version=3
        ),
    )
    lease = await registry.acquire(Acquire(**identity, request_id="one-request"))
    assert (lease.backend_id, lease.weight_version) == ("one", 3)
    await registry.release(
        Release(**identity, lease_id=lease.lease_id, outcome="completed")
    )
    assert (await registry.snapshot(**identity))["outstanding"] == 0


if __name__ == "__main__":
    asyncio.run(smoke())
    print("Routing smoke test passed")
