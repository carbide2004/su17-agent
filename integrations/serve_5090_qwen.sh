#!/usr/bin/env bash
# Start the verified ModelScope checkpoint on one explicitly selected idle card.
set -e -o pipefail
execution=(--enforce-eager)
affinity=()
timeout_s=2700
usage() {
    printf 'Usage: %s [--cuda-graphs] [--cpu-list LIST] [--timeout SECONDS] MODEL_RUN GPU PORT CONTEXT_TOKENS PRIVATE_AGENT_RUN\n' "$0" >&2
    exit 2
}
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --cuda-graphs) execution=(); shift ;;
        --cpu-list)
            [[ ${2:-} =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || usage
            affinity=(taskset -c "$2")
            shift 2 ;;
        --timeout)
            [[ ${2:-} =~ ^[0-9]+$ && ${2:-0} -ge 60 && ${2:-0} -le 28800 ]] || usage
            timeout_s=$2
            shift 2 ;;
        *) usage ;;
    esac
done
[[ $# == 5 ]] || usage
[[ $(id -un) == haowen ]]
case $(hostname) in
    ubuntu-SYS-522GA-NRT)
        root=/data3/haowen/px4-pegasus
        model="$root/models/qwen38-27b-nvfp4-HXIaGG/model"
        fraction=0.92 ;;
    pro-5000)
        root=/data2/haowen/px4-pegasus
        model="$root/models/qwen38-27b-nvfp4/model"
        fraction=0.45 ;;  # 72 GB cards: leave room for the simulator on the same card.
    ubun)
        root=/nvme3/haowen/px4-pegasus
        model="$root/models/qwen38-27b-gptq-int4/model"
        fraction=0.60 ;;  # 80 GB A800: leaves headroom for co-located Isaac Sim (~5 GB).
    *) exit 2 ;;
esac
cd -- "$1"
run=$(pwd -P)
[[ $run == "$1" && ( $run == "$root"/runs/su17-model-* || $run == "$root"/runs/iris-model-* ) && -O . && $(stat -c '%a' .) == 700 ]]
gpu=$2
port=$3
context=$4
[[ $context == 8192 || $context == 12288 || $context == 16384 || $context == 32768 ]]
cache_run=$5
[[ $cache_run == "$root"/runs/su17-agent-* && $(realpath -e "$cache_run") == "$cache_run" && -O $cache_run && $(stat -c '%a' "$cache_run") == 700 ]]
[[ $gpu =~ ^[0-7]$ && $port =~ ^[0-9]{4,5}$ && $port -ge 1024 && $port -le 65535 ]]
[[ -z $(ss -H -ltn "sport = :$port") && -x venv/bin/vllm && -O venv/bin/vllm ]]
[[ $(realpath -e "$model") == "$model" && -O $model && -f $model/config.json && -O $model/config.json ]]
IFS=, read -r uuid free util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
uuid=${uuid// /}; free=${free// /}; util=${util// /}
[[ $uuid == GPU-* && $util == 0 && $free =~ ^[0-9]+$ && $free -ge 30720 ]]
umask 077
# Other users on the server can also reach its loopback interface.
# The existing model environment is an input, not a run output directory.
key="$run/api-key"
[[ -f $key && -O $key && ! -L $key && $(stat -c '%a' "$key") == 600 ]]
IFS= read -r VLLM_API_KEY < "$key"
[[ $VLLM_API_KEY =~ ^[a-zA-Z0-9_-]{43}$ ]]
export VLLM_API_KEY
export CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$cache_run/cache" HF_HOME="$cache_run/cache/hf" VLLM_CACHE_ROOT="$cache_run/cache/vllm"
export VLLM_NO_USAGE_STATS=1
mkdir "$cache_run/model-$port-home"
# vLLM includes a UUID in Unix socket paths, which must fit in 107 bytes.
export HOME="$cache_run/model-$port-home" TMPDIR="$cache_run"
export PATH="$run/venv/bin:$PATH"
expected_cap="(12, 0)"
backend_args=(
    --kv-cache-dtype fp8
    --attention-backend TRITON_ATTN
    --mm-encoder-attn-backend TORCH_SDPA
    --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"cutlass"}}'
)
if [[ $(hostname) == ubun ]]; then
    expected_cap="(8, 0)"
    backend_args=()
    export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_DIR="$cache_run/cache/triton"
else
    # Triton 3.7 bundles a CUDA 13.1 Blackwell assembler; R570 cannot load its cubins.
    ptxas="$run/venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas"
    [[ -x $ptxas && -O $ptxas ]]
    export TRITON_PTXAS_BLACKWELL_PATH="$ptxas" VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0
    export TRITON_CACHE_DIR="$cache_run/cache/triton-cu129"
    headers="$run/python-headers/Python-3.12.15"
    if [[ -f $headers/Include/Python.h && -f $headers/pyconfig.h ]]; then
        export CPATH="$headers/Include:$headers${CPATH:+:$CPATH}"
    fi
fi
ulimit -c 0
printf 'Run %s; Qwen GPU %s; endpoint http://127.0.0.1:%s/v1\n' "$run" "$gpu" "$port"
"$run/venv/bin/python" - "$expected_cap" <<'PY'
import ast, sys, torch
expected = ast.literal_eval(sys.argv[1])
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability() == expected, torch.cuda.get_device_capability()
a = torch.arange(32, dtype=torch.float32, device='cuda')
assert float(a.sum().item()) == 496.0
print('torch', torch.__version__, 'runtime CUDA', torch.version.cuda, 'cap', expected, 'basic CUDA operation passed', flush=True)
PY
set -o noclobber
exec "${affinity[@]}" timeout --signal=INT --kill-after=15s "${timeout_s}s" "$run/venv/bin/vllm" serve "$model" \
    --served-model-name su17-qwen --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 "${execution[@]}" --gpu-memory-utilization "$fraction" \
    --max-model-len "$context" --max-num-seqs 1 "${backend_args[@]}" \
    --limit-mm-per-prompt '{"image":6,"video":0}' \
    --chat-template "$model/chat_template.jinja" \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    > "$cache_run/vllm-$port.log" 2>&1
