#!/usr/bin/env bash
set -euo pipefail

run_dir=$1
model=$2
data_dir=$3
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled HF_DATASETS_CACHE="$run_dir/cache"
export PYTHONDONTWRITEBYTECODE=1
# CUDA's assembler supports the SMs targeted by the selected toolkit. The
# assembler bundled with older Triton releases cannot assemble sm_103a kernels.
if [[ -z "${TRITON_PTXAS_PATH:-}" ]] && command -v ptxas >/dev/null; then
    TRITON_PTXAS_PATH=$(command -v ptxas)
    export TRITON_PTXAS_PATH
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
    export CUDA_VISIBLE_DEVICES
fi
export PILOT_REPLAY_PYTHONPATH="$run_dir/replay-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH="$run_dir/${PILOT_DEPS_DIR:-deps}${PYTHONPATH:+:$PYTHONPATH}"
cd "$run_dir"
export RAY_NAMESPACE="${RAY_NAMESPACE:-areal-routing-$(basename "$run_dir")}"
replay_dir="$run_dir/${PILOT_REPLAY_DIR:-replay}"
train_dir="$run_dir/${PILOT_TRAIN_DIR:-train}"
mkdir -p "$replay_dir" "$train_dir"
printf 'host=%s visible_gpus=%s python=%s\n' "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}" "$(command -v python)"
python - <<'PY'
import torch
import sglang
print("torch:", torch.__version__, "sglang:", sglang.__version__)
assert torch.cuda.device_count() == 2
for idx in range(2):
    print(idx, torch.cuda.get_device_name(idx))
    assert float((torch.ones(4, device=f"cuda:{idx}") + 1).sum().cpu()) == 8
PY
if [[ "${PILOT_PHASE:-both}" == train ]]; then
    inventory_dir="$train_dir"
else
    inventory_dir="$replay_dir"
fi
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name --format=csv > "$inventory_dir/gpu-inventory.csv"
replay_status=0
if [[ "${PILOT_PHASE:-both}" != train ]]; then
timeout 12m python -u ./pilot/live_replay.py run --source "$run_dir/replay-runtime" --model "$model" --output "$replay_dir" \
  --pairs "${PILOT_REPLAY_PAIRS:-2}" \
  > "$replay_dir/driver.log" 2>&1 || replay_status=$?
printf '%s\n' "$replay_status" > "$replay_dir/exit-code"
if (( replay_status != 0 )); then
    tail -35 "$replay_dir/driver.log"
fi
fi
# A failed standalone warm-up has already invalidated this GPU run.
if (( replay_status != 0 )) && [[ ! -f "$replay_dir/backends-ready" ]]; then
    exit "$replay_status"
fi
if [[ "${PILOT_PHASE:-both}" == replay ]]; then exit "$replay_status"; fi

export PYTHONPATH="$run_dir/pilot:$run_dir/candidate:$run_dir/deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${PILOT_TRAIN_ENGINE:-megatron}" == megatron ]]; then
    export BENCH_TRAIN_DIR="$train_dir"
    BENCH_PROBE_SESSION=$(python -c 'import uuid; print(uuid.uuid4().hex)')
    export BENCH_PROBE_SESSION
    printf '%s\n' "$BENCH_PROBE_SESSION" > "$train_dir/probe-session"
    unset PILOT_ATTACH_REPLICAS
fi
export PILOT_ROUTER_KEY="$(python -c 'import secrets; print(secrets.token_hex(24))')"
port=$(python - <<'PY'
import socket
with socket.socket() as s:
    s.bind(('127.0.0.1', 0))
    print(s.getsockname()[1])
PY
)
python -u -m live_train router --port "$port" --audit "$train_dir/router-events.jsonl" \
    > "$train_dir/router.log" 2>&1 &
router_pid=$!
cleanup() {
    if kill -0 "$router_pid" 2>/dev/null; then kill "$router_pid" || true; fi
    wait "$router_pid" || true
}
trap cleanup EXIT
for ((try=0; try<180; try++)); do
    if curl --noproxy '*' -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$router_pid" 2>/dev/null; then
        tail -35 "$train_dir/router.log"
        exit 1
    fi
    sleep 1
done
curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null
export PILOT_ROUTER_PORT="$port"
python - "$run_dir" "$model" "$train_dir" <<'PY'
from pathlib import Path
import os
import sys
import yaml
import torch
import torch_memory_saver
out = Path(sys.argv[1])
train_dir = Path(sys.argv[3])
config = yaml.safe_load((out / 'candidate/examples/math/gsm8k_grpo_awex_colocate.yaml').read_text())
config.update(experiment_name="areal-rollout-balancing-pilot", trial_name="candidate", total_train_steps=2, total_train_epochs=1, export_style="concat")
config['scheduler']['type']='local'
config['cluster']['fileroot']=str(train_dir)
config['cluster']['name_resolve']['nfs_record_root']=str(train_dir/'name-resolve')
config['rollout'].update(backend='sglang:d2t1p1', max_concurrent_rollouts=8, max_head_offpolicyness=0, dump_to_file=True)
config['rollout']['backend_routing']={
    'enabled': True, 'capacity': 4, 'router_addr': f"http://127.0.0.1:{os.environ['PILOT_ROUTER_PORT']}", 'admin_api_key': '${oc.env:PILOT_ROUTER_KEY}',
}
if os.environ.get('PILOT_TRAIN_ENGINE', 'megatron') == 'megatron':
    config['actor']['path'] = sys.argv[2]
    assert config['actor']['backend'] == 'megatron:d2' and config['actor']['weight_update_mode'] == 'awex'
    config['rollout']['backend_routing']['metadata_timeout'] = 120
    config['sglang'].update(max_running_requests=4, context_length=2048, mem_fraction_static=0.35, disable_cuda_graph=True)
    if torch.cuda.get_device_capability(0)[0] >= 10:
        config['sglang']['attention_backend'] = 'triton'
else:
    config['actor'].update(path=sys.argv[2], backend='fsdp:d2t1p1', weight_update_mode='disk', attn_impl='sdpa')
    config['actor']['scheduling_spec'][0]['env_vars'].update(TMS_INIT_ENABLE='1', TMS_INIT_ENABLE_CPU_BACKUP='1')
    config['rollout']['scheduling_strategy'] = {'type': 'colocation', 'target': 'actor'}
    config['sglang'].update(max_running_requests=4, context_length=2048, mem_fraction_static=0.35, disable_cuda_graph=True, attention_backend='trtllm_mha')
    if os.environ.get('PILOT_ATTACH_REPLICAS') == '1':
        config['sglang']['skip_tokenizer_init'] = False
        config['rollout']['scheduling_strategy']['fork'] = False
site = Path(torch_memory_saver.__file__).resolve().parent.parent
cuda_major = torch.version.cuda.split('.')[0]
hook = site / f'torch_memory_saver_hook_mode_preload_cu{cuda_major}.abi3.so'
runtime = site / f'nvidia/cu{cuda_major}/lib'
library_path = os.environ.get('LD_LIBRARY_PATH', '')
train_env = config['actor']['scheduling_spec'][0]['env_vars']
if hook.is_file():
    train_env['LD_PRELOAD'] = str(hook)
if (runtime / f'libcudart.so.{cuda_major}').is_file():
    library_path = os.pathsep.join(filter(None, (str(runtime), library_path)))
if library_path:
    train_env['LD_LIBRARY_PATH'] = library_path
config['gconfig'].update(max_new_tokens=48,max_tokens=1024)
config['train_dataset'].update(batch_size=4,num_workers=0,pin_memory=False)
config['valid_dataset'].update(batch_size=4,num_workers=0,pin_memory=False)
for section in ('saver','evaluator'):
    config[section].update(freq_epochs=None, freq_steps=None, freq_secs=None)
config['stats_logger']['wandb']['mode']='disabled'
(train_dir / 'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
PY
train_status=0
timeout 18m python -u -m live_train train --config "$train_dir/config.yaml" \
  --train-data "$data_dir/train-00000-of-00001.parquet" \
  > "$train_dir/driver.log" 2>&1 || train_status=$?
printf '%s\n' "$train_status" > "$train_dir/exit-code"
printf 'replay exit=%s train exit=%s\n' "$replay_status" "$train_status"
if (( train_status != 0 )); then tail -35 "$train_dir/driver.log"; fi
if (( replay_status || train_status )); then exit 1; fi
grade_args=()
if [[ "${PILOT_TRAIN_ENGINE:-megatron}" == fsdp ]]; then grade_args+=(--legacy-fsdp); fi
python "$run_dir/pilot/check_training.py" "$train_dir" "${grade_args[@]}" > "$train_dir/verification.json"
