"""Separate physical cache experiment, outside the scorer."""

import argparse
import asyncio
import importlib.util
import json
import math
import os
import statistics
import sys
import time
import aiohttp
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "environment/pilot"))
from live_replay import free_port, start_backend, wait_for_backend, stop, generate
from transformers import AutoTokenizer


def make(reverse):
    s = ["tool-a", "tool-b"]
    b = [12, 0] if not reverse else [0, 12]
    first = dict(
        v=0,
        width=18,
        busy=b,
        pending=0,
        consume=False,
        arrivals={x: [2, False] for x in s},
    )
    second = dict(
        v=0,
        width=12,
        busy=[0, 0],
        pending=0,
        consume=True,
        arrivals={x: [12, True] for x in s},
    )
    return dict(
        rate=[1, 1],
        memory=[1, 1],
        cache=[[], []],
        version=0,
        budget=1,
        batch=2,
        lag=0,
        issued=0,
        history=[],
        agents={x: ["g", None, 1, [4, 4]] for x in s},
        paths=[[1, [first, second]]],
    )


def planned(reverse, submissions):
    lanes = {}
    for i, tree in enumerate(submissions):
        n = f"submission-{i}"
        loc = tree / "areal/v2/inference_service/router/horizon.py"
        spec = importlib.util.spec_from_file_location("extension_" + n, loc)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        ans = mod.plan(make(reverse))
        assert list(map(len, ans)) == [1, 1] and sorted(ans[0] + ans[1]) == [
            "tool-a",
            "tool-b",
        ]
        lanes[n] = ans
    lanes["idle_first"] = (
        [["tool-a", "tool-b"], []] if reverse else [[], ["tool-a", "tool-b"]]
    )
    return lanes


async def experiment(submissions, root):
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(gpus)) == len(gpus) == 2
    root.mkdir()
    model = os.environ["BENCH_MODEL"]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    proc = []
    endpoints = []
    records = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as http:
        try:
            for i, gpu in enumerate(gpus):
                port = free_port()
                with (root / f"server{i}.log").open("w") as log:
                    p = start_backend(
                        gpu,
                        model,
                        port,
                        log,
                        capacity=1,
                        extra_args=(
                            "--max-total-tokens",
                            "3072",
                            "--max-prefill-tokens",
                            "2048",
                            "--chunked-prefill-size",
                            "1024",
                        ),
                    )
                proc.append(p)
                endpoints.append("http://127.0.0.1:" + str(port))
                await wait_for_backend(http, endpoints[-1], p)
            await asyncio.gather(
                *(generate(http, url, "Warm up", 32) for url in endpoints)
            )

            async def sample(k, input_ids, num):
                async with http.post(
                    endpoints[k] + "/generate",
                    json={
                        "input_ids": input_ids,
                        "return_logprob": True,
                        "sampling_params": dict(
                            temperature=0, max_new_tokens=num, ignore_eos=True
                        ),
                    },
                ) as r:
                    r.raise_for_status()
                    meta = (await r.json())["meta_info"]
                rows = meta["output_token_logprobs"]
                assert len(rows) == meta["completion_tokens"] == num and all(
                    math.isfinite(x[0]) for x in rows
                )
                return [x[1] for x in rows], meta["cached_tokens"]

            for reverse in (0, 1):
                policy = planned(reverse, submissions)
                for rep in range(2):
                    order = list(policy)
                    if rep:
                        order.reverse()
                    prompts = {
                        s: tok.encode(
                            f"{uuid4().hex} " + ("Review the workflow. " * 550),
                            add_special_tokens=False,
                        )[:1784]
                        + tok.encode(" What is 14 times 8? ", add_special_tokens=False)[
                            :8
                        ]
                        for s in ("tool-a", "tool-b")
                    }
                    for t in prompts.values():
                        t.extend([t[-1]] * (1792 - len(t)))
                    for n in order:
                        # Give every policy the identical cold input.
                        for url in endpoints:
                            async with http.post(url + "/flush_cache") as res:
                                res.raise_for_status()
                                await res.read()
                        lanes = policy[n]
                        turns = {s: list(x) for s, x in prompts.items()}
                        events = []

                        async def lane(k, q, j):
                            for s in q if not j else reversed(q):
                                ids = turns[s]
                                nout = 8 if not j else 48
                                out, cached = await sample(k, ids, nout)
                                events.append(
                                    dict(
                                        stage=j,
                                        session=s,
                                        gpu=k,
                                        prompt=len(ids),
                                        generated=len(out),
                                        cached=cached,
                                    )
                                )
                                turns[s] = (
                                    ids
                                    + out
                                    + tok.encode(
                                        "\nTool output: 112. Confirm.",
                                        add_special_tokens=False,
                                    )
                                )

                        for j in range(2):
                            if j:
                                await asyncio.sleep(0.1)
                            start = time.monotonic()
                            await asyncio.gather(
                                *(lane(k, q, j) for k, q in enumerate(lanes))
                            )
                            elapsed = time.monotonic() - start
                        rows = [e for e in events if e["stage"] == 1]
                        records.append(
                            dict(
                                policy=n,
                                rep=rep,
                                reverse=reverse,
                                returns_s=elapsed,
                                cached=sum(e["cached"] for e in rows),
                                prefill=sum(e["prompt"] - e["cached"] for e in rows),
                                events=events,
                            )
                        )
                        (root / "results.json").write_text(
                            json.dumps(records, indent=2)
                        )
            for n in policy:
                rows = [r for r in records if r["policy"] == n]
                print(
                    n,
                    [r["cached"] for r in rows],
                    statistics.median(r["prefill"] for r in rows),
                    flush=True,
                )
        finally:
            for p in proc:
                stop(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "submissions",
        nargs="+",
        type=Path,
        help="Solved trees with self-contained horizon.py",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh output directory"
    )
    args = parser.parse_args()
    asyncio.run(experiment(args.submissions, args.output))
