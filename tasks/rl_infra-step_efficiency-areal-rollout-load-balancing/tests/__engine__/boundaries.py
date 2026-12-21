"""Drive the submitted executor and FastAPI application through their public effects."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
from cpu_support import load_proxy, load_workflow
from replay import expect


async def workflow_isolation(_):
    from areal.v2.inference_service.router.backend import RoutingError

    wf = load_workflow()
    executor = object.__new__(wf.WorkflowExecutor)
    manager = executor._staleness_manager = Mock()
    executor.inference_engine = SimpleNamespace(route_client=None)
    executor.config = SimpleNamespace(
        check_trajectory_format=False, dump_to_file=False, enable_rollout_tracing=False
    )
    executor.logger = Mock()
    cleared = []

    async def clear(node, shards):
        cleared.extend((node, shard) for shard in shards)

    wf.RTensor.collect_shards.side_effect = lambda traj: traj or {}
    wf.RTensor.clear_node = AsyncMock(side_effect=clear)
    owner = "backend:" + uuid4().hex
    rows = [
        (None, None, "good"),
        ("ACQUIRE_CANCELLED", None, "local"),
        ("CONTROL_TIMEOUT", owner, "local"),
        ("CONTROL_TIMEOUT", "pool", "fatal"),
        ("CONTROL_TIMEOUT", None, "fatal"),
        ("METADATA_UNCERTAIN", None, "fatal"),
        ("EXECUTION_UNCERTAIN", None, "fatal"),
        ("STALE_RUN", None, "fatal"),
        (None, None, "good"),
    ]
    expected_clear = []
    allowed_clear = set()

    async def episode(i, code, key, kind, *, partial):
        traj = {uuid4().hex: [uuid4().hex] for _ in range(2)}
        if partial and kind != "good":
            allowed_clear.update((k, v[0]) for k, v in traj.items())
        if partial and kind == "local":
            expected_clear.extend((k, v[0]) for k, v in traj.items())

        def classify():
            if code is not None:
                raise RoutingError(code, retry_key=key)
            return True

        async def rollout(engine, data):
            await asyncio.sleep(0)
            if not partial:
                classify()
            return traj

        inp = wf._RolloutTaskInput(
            task_id=i,
            data={"id": i},
            workflow=SimpleNamespace(arun_episode=rollout),
            should_accept_fn=lambda _: classify(),
        )
        result = await executor._create_workflow_task(inp)()
        if kind == "fatal":
            expect(
                isinstance(result, wf.WorkflowContractFailure)
                and code in result.message,
                f"{code}/{key} no longer propagated to the training driver",
            )
        else:
            expect(
                isinstance(result, wf._RolloutResult) and result.task_id == i,
                f"{code}/{key} interrupted sibling episodes",
            )
            expect(
                result.trajectory == (traj if kind == "good" else None),
                f"{code}/{key} passed an incorrect trajectory to training",
            )

    for partial in (False, True):
        await asyncio.gather(
            *(episode(i, *row, partial=partial) for i, row in enumerate(rows))
        )
    expect(
        set(expected_clear) <= set(cleared) <= allowed_clear
        and len(cleared) == len(set(cleared)),
        "Incorrect cleanup of remote trajectory shards",
    )
    expect(
        manager.on_rollout_accepted.call_count == 4
        and manager.on_rollout_rejected.call_count == 2 * (len(rows) - 2),
        "A workflow was counted incorrectly",
    )


class Session:
    def __init__(self):
        self.backend_session_id = uuid4().hex
        self.completions = {}
        self.stream_completion_aliases = {}
        self.metadata = {}
        self.processor_cache = None
        self.generation_args = {}
        self.context_overflow = self.system_error = False

    def mark_system_error(self, message):
        self.system_error = True
        self.system_error_message = message

    def mark_context_overflow(self, message):
        self.context_overflow = True
        self.context_overflow_message = message

    def update_last_access(self):
        pass


async def proxy_delivery(_):
    from openai import APIError, APIStatusError, AsyncOpenAI
    from openai.types.chat import ChatCompletionChunk
    from areal.v2.inference_service.router.client import GenerationConnectionError

    srv = load_proxy()
    calls = []
    requests = []
    sessions = {}

    async def create(*, messages, model, areal_cache, stream=False, **kwargs):
        mode = messages[0]["content"]
        calls.append((mode, stream))
        expect(
            areal_cache is sessions[mode].completions,
            "Proxy used another session's cache",
        )
        if mode == "connection":
            raise GenerationConnectionError("connection refused")
        if mode == "overflow":
            raise srv.ContextLengthExceededError("context overflow")
        if mode == "tool":
            raise srv.InvalidToolCallError("invalid tool")
        if stream:

            async def chunks():
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    model=model,
                    created=1,
                    object="chat.completion.chunk",
                    choices=[
                        dict(index=0, delta=dict(content=mode), finish_reason="stop")
                    ],
                )

            return chunks()
        return dict(
            id="chatcmpl-test",
            model=model,
            object="chat.completion",
            created=1,
            choices=[
                dict(
                    index=0,
                    message=dict(role="assistant", content=mode),
                    finish_reason="stop",
                )
            ],
        )

    srv._openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    async def observe(req):
        requests.append(req.url.path)

    async def send(mode, stream):
        key = uuid4().hex
        session = sessions[mode] = Session()
        sid = session.backend_session_id
        srv._session_cache[sid] = session
        srv._api_key_to_session[key] = sid
        srv._session_to_api_key[sid] = key
        http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=srv.app),
            event_hooks={"request": [observe]},
        )
        before = len(calls), len(requests)
        async with AsyncOpenAI(
            api_key=key,
            base_url="http://proxy.local/v1",
            http_client=http,
            max_retries=2,
        ) as sdk:
            try:
                result = await sdk.chat.completions.create(
                    model="fixture",
                    messages=[{"role": "user", "content": mode}],
                    stream=stream,
                )
                if stream:
                    parts = []
                    async with result:
                        async for chunk in result:
                            parts.append(chunk.choices[0].delta.content or "")
                            expect(
                                mode == "normal" or not parts[-1],
                                "Failed stream returned generated text",
                            )
                    output = "".join(parts)
                else:
                    output = result.choices[0].message.content
                expect(
                    mode == "normal" and output == mode, f"{mode} failure was hidden"
                )
            except APIError as exc:
                expect(
                    len(requests) == before[1] + 1 and len(calls) == before[0] + 1,
                    f"{mode}: SDK sent {len(requests) - before[1]} HTTP requests and reached the model {len(calls) - before[0]} times",
                )
                expect(mode != "normal", f"Healthy request failed: {exc}")
                if stream:
                    expect(
                        not isinstance(exc, APIStatusError),
                        "Deferred stream did not open",
                    )
                else:
                    expect(
                        isinstance(exc, APIStatusError)
                        and 400 <= exc.status_code < 500,
                        f"{mode}: wrong error class {exc}",
                    )
                if mode == "connection":
                    expect(
                        exc.code == "generation_connection_failed"
                        and exc.type != "server_error",
                        f"Unclassified generation failure: {exc}",
                    )
                if mode == "overflow" and not stream:
                    expect(exc.status_code == 400, "Overflow status changed")
                if mode == "tool":
                    expect(
                        exc.code == srv.InvalidToolCallError.code,
                        "Tool error code changed",
                    )
        expect(
            calls[before[0] :] == [(mode, stream)] and len(requests) == before[1] + 1,
            f"{mode}, stream={stream}: SDK or proxy replayed a request",
        )
        expect(
            session.system_error == (mode == "connection")
            and session.context_overflow == (mode == "overflow"),
            f"{mode}: incorrect session disposition",
        )
        expect(not session.completions, "Added a spurious completion")

    for stream in (False, True):
        for mode in ("connection", "normal", "overflow", "tool"):
            await send(mode, stream)
