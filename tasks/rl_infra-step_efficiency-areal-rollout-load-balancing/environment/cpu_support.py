"""Lightweight dependencies for importing the two submitted production modules.

Use in an isolated CPU process only. It does not emulate a trainer or a model.
The GPU runner imports the modules directly in the complete training stack.
"""

import sys
from contextlib import nullcontext
from types import ModuleType
from unittest.mock import Mock

from pydantic import BaseModel


def _module(name, **exports):
    module = ModuleType(name)
    vars(module).update(exports)
    sys.modules[name] = module
    return module


class ContextLengthExceededError(Exception):
    pass


class InvalidToolCallError(Exception):
    code = "invalid_tool_call"


def load_workflow():
    _module("torch")
    _module("torch.distributed")
    _module("torchdata.stateful_dataloader", StatefulDataLoader=object)
    _module("aiofiles")
    _module("aiofiles.os")
    _module("areal.api", RolloutWorkflow=object)
    _module("areal.api.cli_args", InferenceEngineConfig=object)
    _module("areal.infra.rpc.rtensor", RTensor=Mock())
    _module(
        "areal.infra.async_task_runner",
        AsyncTaskRunner=object,
        TaskQueueFullError=RuntimeError,
        TimedResult=object,
    )
    _module("areal.infra.staleness_manager", StalenessManager=object)
    _module(
        "areal.utils.rollout_metrics",
        ConsumedMetrics=dict,
        Metrics=dict,
        capture_metrics=lambda: nullcontext({}),
        get_arena_stream_name=lambda _: None,
    )
    _module(
        "areal.infra.workflow_context",
        WorkflowContext=Mock(),
        set=Mock(),
        stat_scope=Mock(),
    )
    _module(
        "areal.experimental.openai.types",
        InteractionWithTokenLogpReward=BaseModel,
        concat_string_interactions=Mock(),
        concat_tensor_interactions=Mock(),
    )
    _module(
        "areal.utils.perf_tracer",
        set_task_id=Mock(),
        trace_perf=lambda *a, **kw: lambda f: f,
        trace_session_event=Mock(),
    )
    _module("areal.utils.stats_tracker", get=Mock())
    _module("areal.infra.utils.concurrent", get_executor=Mock())
    _module("areal.utils.data", RolloutGroup=BaseModel, cycle_dataloader=Mock())
    from areal.infra import workflow_executor

    return workflow_executor


def load_proxy():
    _module("uvicorn")
    _module("anthropic.types.message", Message=BaseModel)
    _module("areal.api.cli_args", NameResolveConfig=object)
    _module(
        "areal.experimental.openai.anthropic",
        translate_anthropic_request=Mock(),
        translate_anthropic_response=Mock(),
        translate_anthropic_stream=Mock(),
    )
    _module(
        "areal.experimental.openai.client",
        ArealOpenAI=object,
        ContextLengthExceededError=ContextLengthExceededError,
    )
    _module(
        "areal.experimental.openai.tool_call_parser",
        InvalidToolCallError=InvalidToolCallError,
    )
    _module("areal.experimental.openai.types", InteractionWithTokenLogpReward=BaseModel)
    _module("areal.infra.processor_cache", ProcessorCacheRegistry=Mock)
    _module(
        "areal.infra.rpc.serialization",
        deserialize_value=Mock(),
        serialize_value=Mock(),
    )
    _module("areal.infra.utils.http", validate_admin_api_key=Mock())
    for name in ("name_resolve", "names", "seeding", "stats_tracker"):
        _module("areal.utils." + name)
    _module("areal.utils.dynamic_import", import_from_string=Mock())
    _module("areal.utils.hf_utils", load_hf_processor_and_tokenizer=Mock())
    _module("areal.utils.network", find_free_ports=Mock(), gethostip=Mock())
    _module(
        "areal.experimental.openai.proxy.tensor_reference",
        GroupTensorStoreRegistry=Mock,
    )
    _module(
        "areal.experimental.openai.proxy.server",
        ANTHROPIC_MESSAGES_PATHNAME="v1/messages",
        CHAT_COMPLETIONS_PATHNAME="chat/completions",
        DEFAULT_ADMIN_API_KEY="",
        EXPORT_TRAJECTORIES_PATHNAME="rl/export_trajectories",
        GRANT_CAPACITY_PATHNAME="rl/grant_capacity",
        OPENAI_CHAT_COMPLETIONS_PATHNAME="v1/chat/completions",
        RESPONSES_PATHNAME="v1/responses",
        RL_END_PROCESSOR_CACHE_GROUP_PATHNAME="rl/end_processor_cache_group",
        RL_END_SESSION_PATHNAME="rl/end_session",
        RL_FETCH_SHARED_TENSORS_PATHNAME="rl/fetch_shared_tensors",
        RL_SET_REWARD_PATHNAME="rl/set_reward",
        RL_START_SESSION_PATHNAME="rl/start_session",
        ExportTrajectoriesRequest=BaseModel,
        ExportTrajectoriesResponse=BaseModel,
        FetchSharedTensorsRequest=BaseModel,
        FetchSharedTensorsResponse=BaseModel,
        ProcessorCacheGroupRequest=BaseModel,
        SessionData=object,
        SetRewardRequest=BaseModel,
        StartSessionRequest=BaseModel,
        StartSessionResponse=BaseModel,
        derive_session_gateway_api_key=lambda key: key,
        derive_session_gateway_token=Mock(),
        serialize_interactions=Mock(),
    )
    from areal.experimental.openai.proxy import proxy_rollout_server

    return proxy_rollout_server
