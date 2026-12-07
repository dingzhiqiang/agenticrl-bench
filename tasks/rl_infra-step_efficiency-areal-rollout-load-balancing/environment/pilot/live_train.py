"""Run two real AReaL updates with a deterministic two-turn workload."""

import argparse
import json
import os
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

from datasets import Dataset, load_dataset

from examples.multi_turn_math.config import MultiTurnGRPOConfig
from examples.multi_turn_math.gsm8k_rl_mt import MultiturnRLVRWorkflow

from areal import PPOTrainer
from areal.api.cli_args import load_expr_config
from areal.experimental.openai import ArealOpenAI
from areal.utils.hf_utils import load_hf_tokenizer


class PilotTrainer(PPOTrainer):
    def __init__(self, config, *, replicas, **kwargs):
        self.pilot_replicas = replicas
        super().__init__(config, **kwargs)

    def _init_rollout(self, rollout_config, is_eval=False, lora_path=None):
        if is_eval or self.pilot_replicas is None:
            return super()._init_rollout(rollout_config, is_eval, lora_path)
        from areal.engine.sglang_remote import RemoteSGLangEngine

        controller = RemoteSGLangEngine.as_controller(
            deepcopy(rollout_config), self.scheduler
        )
        controller.initialize(role="rollout", server_infos=self.pilot_replicas)
        return controller


class PilotWorkflow(MultiturnRLVRWorkflow):
    async def arun_episode(self, engine, data):
        client = ArealOpenAI(
            engine=engine,
            tokenizer=self.tokenizer,
            chat_template_type=self.chat_template_type,
        )
        messages = list(data["messages"])
        for prompt in ("", "Check your arithmetic and give your final answer."):
            if prompt:
                messages.append({"role": "user", "content": prompt})
            result = await client.chat.completions.create(
                messages=messages, **self.agent.gconfig.to_openai_args_dict()
            )
            message = result.choices[0].message
            messages.append(message)
            score = await self.agent.async_reward_fn(
                result=message.content, answer=data["answer"]
            )
            client.set_reward(result.id, score)
        return client.export_interactions(style=self.export_style)


def load_rows(file, count):
    source = load_dataset("parquet", data_files=str(file), split="train").select(
        range(count)
    )
    return Dataset.from_list(
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": row["question"]
                        + "\nPut your final answer within \\boxed{}.",
                    }
                ],
                "answer": row["answer"],
            }
            for row in source
        ]
    )


def train(config_path, train_path):
    config, _ = load_expr_config(["--config", str(config_path)], MultiTurnGRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)
    kwargs = {
        "reward_fn": "examples.multi_turn_math.gsm8k_rl_mt.gsm8k_reward_fn",
        "gconfig": config.gconfig,
        "tokenizer": tokenizer,
        "export_style": "concat",
        "max_turns": 2,
    }
    replicas = nullcontext()
    if os.getenv("PILOT_ATTACH_REPLICAS") == "1":
        from training_replicas import training_replicas

        replicas = training_replicas(config, config_path.parent)
    with (
        replicas as server_infos,
        PilotTrainer(
            config,
            replicas=server_infos,
            train_dataset=load_rows(train_path, 16),
        ) as trainer,
    ):
        if os.getenv("BENCH_PROBE_SESSION"):
            from weight_probe import install_probe

            install_probe(trainer, config_path.parent, tokenizer)
        trainer.train(workflow="live_train.PilotWorkflow", workflow_kwargs=kwargs)


class Auditor:
    """Write only the Router events required for replay and training verification."""

    def __init__(self, app, output, relay=None):
        self.relay = relay
        self.app = app
        self.output = output

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not (path == "/route" or path.startswith("/routing/"))
        ):
            await self.app(scope, receive, send)
            return

        request, response = bytearray(), bytearray()
        status = None

        async def track_body():
            event = await receive()
            request.extend(event.get("body", b""))
            return event

        start = None

        async def track_response(message):
            nonlocal start, status
            if message["type"] == "http.response.start":
                start = message
                status = start["status"]
                return
            response.extend(message.get("body", b""))
            if message.get("more_body"):
                return
            req = json.loads(request or b"{}")
            resp = json.loads(response or b"null")
            event = {
                "monotonic": time.monotonic(),
                "path": path,
                "status": status,
                "request": req,
                "response": resp,
            }
            with self.output.open("a") as stream:
                stream.write(json.dumps(event) + "\n")
            body = bytes(response)
            if (
                self.relay
                and path == "/route"
                and status == 200
                and req.get("session_id") == self.relay.session
            ):
                body = json.dumps(await self.relay.lease(req, resp)).encode()
                start = dict(
                    start,
                    headers=[
                        (k, v)
                        for k, v in start["headers"]
                        if k.lower() != b"content-length"
                    ]
                    + [(b"content-length", str(len(body)).encode())],
                )
            await send(start)
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, track_body, track_response)


def run_router(port, output):
    import uvicorn

    from areal.v2.inference_service.router.app import create_app
    from areal.v2.inference_service.router.config import RouterConfig

    app = create_app(RouterConfig(admin_api_key=os.environ["PILOT_ROUTER_KEY"]))
    relay = None
    if os.getenv("BENCH_PROBE_SESSION"):
        from starlette.requests import Request
        from weight_probe import ProbeRelay

        relay = ProbeRelay(output.parent, port)

        @app.post("/bench/{lease_id}/generate")
        async def relay_probe(lease_id: str, request: Request):
            return await relay.generate(lease_id, request)

    uvicorn.run(
        Auditor(app, output, relay), host="127.0.0.1", port=port, log_level="warning"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    for name in ("config", "train-data"):
        training.add_argument(f"--{name}", required=True, type=Path)
    router = modes.add_parser("router")
    router.add_argument("--port", required=True, type=int)
    router.add_argument("--audit", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "router":
        run_router(args.port, args.audit)
    else:
        train(args.config, args.train_data)
