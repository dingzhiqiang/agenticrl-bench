# AReaL rollout load balancing

Implement a capacity-aware Router for multi-turn SGLang rollouts. The starter
uses round robin. The submitted Router must select a healthy replica by
outstanding leases divided by capacity and preserve session ownership.

[Participant instructions](instruction.md) · [Two-GPU exercise](instruction_2gpu.md) · [Scored CPU cases](routing_cases.py) · [Calibration results](CALIBRATION.md)

## Author reproduction

Use Python 3.12 and a Git checkout of the public AReaL repository containing
commit `e37eed3313f26c35b481865ac814374e05c17955`. Run the following from
this directory in a fresh Python environment. Both export paths must be new.

```bash
python -m pip install -r requirements.txt
python prepare.py "$AREAL_REPO" "$WORK/starter"
python prepare.py "$AREAL_REPO" "$WORK/reference" --reference
(cd "$WORK/starter" && python smoke.py)
python grade.py --cpu-only "$WORK/starter"
python grade.py --cpu-only "$WORK/reference"
```

The starter's smoke test passes. Its nine scored cases fail and the grader
exits with status 1. Each case has its own result. The reference passes all nine. Give participants the
exported starter tree. Keep the reference export and grader in the author's
environment. Run untrusted submissions in an isolated verifier.

## Two-GPU validation

On a single isolated node, provide two identical GPUs, the compatible AReaL
runtime, Qwen3-0.6B weights, and a local GSM8K training parquet named
`train-00000-of-00001.parquet`. Set `BENCH_REPO`, `BENCH_MODEL` and
`BENCH_DATA` to those checkout, model and dataset directories. Use fresh
output paths. The author controls the runner and collects both receipts.

```bash
./bench gpu --workload dev --submission "$submission" --output "$results/dev"
python grade.py "$submission" --dev-receipt "$results/dev/gpu-result.json" --output "$results/held-out"
```

Full credit requires nine passing CPU cases and successful public and held-out
GPU runs for the same source fingerprint. The GPU runner exercises SGLang
routing and two colocated Megatron DP2 training updates with AWEX. Short-session
latency, effective throughput and per-GPU SM utilization are reported separately.

This is an author-run task draft. The SGLang replay has been exercised on two
GPUs. Full training validation and Harbor packaging are pending.
