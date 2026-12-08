#!/usr/bin/env bash
# One-command launcher for SU17 Agent (Qwen vLLM + Isaac/PX4 SITL) on 5090, 5000pro, or A800.
# Picks idle GPU(s) automatically, prevents duplicate starts in the same run dir,
# waits until both Qwen /health and SITL mailbox ready==true, and writes demo-session.env.
set -euo pipefail

sim_seconds=200
context_tokens=32768
qwen_gpu=""
sitl_gpu=""
port=""
instance=""
move=1
record=1
scene_manifest=""
scene_presets=()
no_default_scene=0

usage() {
    cat >&2 <<'EOF'
Usage: start_demo.sh [OPTIONS] PRIVATE_RUN
Options:
  --sim-seconds N         SITL simulation horizon in seconds (default: 200)
  --context N             Qwen context tokens: 8192|12288|16384|32768 (default: 32768)
  --qwen-gpu G            Explicit GPU index 0-7 for Qwen (default: auto-pick idle)
  --sitl-gpu G            Explicit GPU index 0-7 for SITL (default: auto-pick idle)
  --port PORT             Explicit loopback port for Qwen (default: auto-pick 18031-18099)
  --instance N            Explicit PX4 instance 20-50 (default: auto-pick free)
  --scene-manifest PATH   Scene manifest JSON (default: $PRIVATE_RUN/scenes/warehouse_rich.json if present)
  --scene-preset NAME     Optional scene preset (repeatable)
  --base-scene            Use base warehouse_with_forklifts.usd without extra scene manifest
  --no-move               Disable --move (hover + yaw only)
  --no-record             Disable --record (skip poses.csv recording)
  -h, --help              Show this help
EOF
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sim-seconds) sim_seconds=${2:?}; shift 2 ;;
        --context) context_tokens=${2:?}; shift 2 ;;
        --qwen-gpu) qwen_gpu=${2:?}; shift 2 ;;
        --sitl-gpu) sitl_gpu=${2:?}; shift 2 ;;
        --port) port=${2:?}; shift 2 ;;
        --instance) instance=${2:?}; shift 2 ;;
        --scene-manifest) scene_manifest=${2:?}; shift 2 ;;
        --scene-preset) scene_presets+=(--scene-preset "${2:?}"); shift 2 ;;
        --base-scene) no_default_scene=1; shift ;;
        --no-move) move=0; record=0; shift ;;
        --no-record) record=0; shift ;;
        -h|--help) usage ;;
        --*) usage ;;
        *) break ;;
    esac
done
[[ $# == 1 ]] || usage
[[ $(id -un) == haowen ]] || { echo "Must run as haowen" >&2; exit 1; }

case $(hostname) in
    ubuntu-SYS-522GA-NRT)
        root=/data3/haowen/px4-pegasus
        model_run="$root/runs/iris-model-cu129-SCitvO"
        action_timeout=60 ;;
    pro-5000)
        root=/data2/haowen/px4-pegasus
        model_run="$root/runs/su17-model-cu129"
        action_timeout=60 ;;
    ubun)
        root=/nvme3/haowen/px4-pegasus
        model_run="$root/runs/su17-model-a800"
        action_timeout=120 ;;
    *) echo "Unsupported host: $(hostname)" >&2; exit 2 ;;
esac

cd -- "$1"
run=$(pwd -P)
[[ $run == "$root"/runs/su17-agent-* && -O . && ! -L . && $(stat -c '%a' .) == 700 ]] || {
    echo "PRIVATE_RUN must be an existing 0700 directory under $root/runs/su17-agent-*" >&2
    exit 2
}
[[ -x "$run/integrations/serve_5090_qwen.sh" || -f "$run/integrations/serve_5090_qwen.sh" ]] || {
    echo "Missing integrations/ under $run" >&2
    exit 2
}

umask 077
env_file="$run/demo-session.env"
if [[ -f "$env_file" ]]; then
    # Refuse duplicate launch if either saved PID is still alive.
    # shellcheck disable=SC1090
    source "$env_file" || true
    for pid in "${QWEN_PID:-}" "${SITL_PID:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            echo "Session already active in $run (PID $pid). Run stop_demo.sh first." >&2
            exit 3
        fi
    done
fi

pick_idle_gpus() {
    local min_free=$1
    nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
        | awk -F',' -v mf="$min_free" '{gsub(/ /,""); if ($2+0 == 0 && $3+0 >= mf) print $1}'
}

if [[ -z "$qwen_gpu" ]]; then
    mapfile -t idle_q < <(pick_idle_gpus 30720)
    [[ ${#idle_q[@]} -ge 1 ]] || { echo "No idle GPU with >= 30 GiB free for Qwen" >&2; exit 3; }
    qwen_gpu=${idle_q[0]}
fi

shared_sitl=0
if [[ -z "$sitl_gpu" ]]; then
    mapfile -t idle_s < <(pick_idle_gpus 24576)
    for g in "${idle_s[@]}"; do
        if [[ "$g" != "$qwen_gpu" ]]; then
            sitl_gpu=$g
            break
        fi
    done
    if [[ -z "$sitl_gpu" ]]; then
        sitl_gpu=$qwen_gpu
        shared_sitl=1
    fi
elif [[ "$sitl_gpu" == "$qwen_gpu" ]]; then
    shared_sitl=1
fi

if [[ -z "$port" ]]; then
    for p in $(seq 18031 18099); do
        if [[ -z $(ss -H -ltn "sport = :$p") ]]; then
            port=$p
            break
        fi
    done
    [[ -n "$port" ]] || { echo "No free loopback port in 18031-18099" >&2; exit 3; }
fi

if [[ -z "$instance" ]]; then
    for inst in $(seq 20 50); do
        if [[ ! -e /tmp/px4_lock-$inst && ! -e /tmp/px4-sock-$inst \
              && -z $(ss -H -ltn "sport = :$((4560+inst))") \
              && -z $(ss -H -lun "sport = :$((14540+inst))") ]]; then
            instance=$inst
            break
        fi
    done
    [[ -n "$instance" ]] || { echo "No free PX4 instance in 20-50" >&2; exit 3; }
fi

if [[ $no_default_scene == 0 && -z "$scene_manifest" && -f "$run/scenes/warehouse_rich.json" ]]; then
    scene_manifest="$run/scenes/warehouse_rich.json"
fi

qwen_pid=""
sitl_pid=""
cleanup_on_error() {
    echo "Startup failed; cleaning up launched processes..." >&2
    if [[ -n "$sitl_pid" ]] && kill -0 "$sitl_pid" 2>/dev/null; then
        (set -o noclobber; : > "$run/land.request") 2>/dev/null || kill -INT "$sitl_pid" 2>/dev/null || true
    fi
    if [[ -n "$qwen_pid" ]] && kill -0 "$qwen_pid" 2>/dev/null; then
        kill -INT "$qwen_pid" 2>/dev/null || true
    fi
}
trap cleanup_on_error ERR

echo "[1/2] Starting Qwen vLLM on GPU $qwen_gpu (port $port, context $context_tokens)..."
nohup bash "$run/integrations/serve_5090_qwen.sh" --cuda-graphs "$model_run" "$qwen_gpu" "$port" "$context_tokens" "$run" \
    > "$run/qwen-launcher.log" 2>&1 < /dev/null &
qwen_pid=$!

ready_qwen=0
for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        ready_qwen=1
        echo "  Qwen ready after $((i*2))s (PID $qwen_pid)"
        break
    fi
    if ! kill -0 "$qwen_pid" 2>/dev/null; then
        echo "Qwen exited early; check $run/qwen-launcher.log and $run/vllm-$port.log" >&2
        exit 1
    fi
    sleep 2
done
[[ $ready_qwen == 1 ]] || { echo "Timed out waiting for Qwen /health" >&2; exit 1; }

sitl_cmd=(bash "$run/integrations/run_5090_sitl.sh")
if [[ $shared_sitl == 1 ]]; then
    sitl_cmd+=(--allow-light-load)
fi
if [[ -n "$scene_manifest" ]]; then
    sitl_cmd+=(--scene-manifest "$scene_manifest")
fi
if [[ ${#scene_presets[@]} -gt 0 ]]; then
    sitl_cmd+=("${scene_presets[@]}")
fi
sitl_cmd+=("$run" "$sitl_gpu" "$instance" "$sim_seconds")
if [[ $move == 1 ]]; then
    sitl_cmd+=(--move)
    if [[ $record == 1 ]]; then
        sitl_cmd+=(--record)
    fi
fi

echo "[2/2] Starting SITL on GPU $sitl_gpu (PX4 instance $instance, ${sim_seconds}s)..."
nohup "${sitl_cmd[@]}" > "$run/sitl-launcher.log" 2>&1 < /dev/null &
sitl_pid=$!

ready_sitl=0
for i in $(seq 1 180); do
    if [[ -f "$run/mailbox/status.json" ]] && grep -q '"ready":true' "$run/mailbox/status.json" 2>/dev/null; then
        ready_sitl=1
        echo "  SITL ready & hovering after $((i*2))s (PID $sitl_pid)"
        break
    fi
    if ! kill -0 "$sitl_pid" 2>/dev/null; then
        echo "SITL exited early; check $run/sitl-launcher.log and $run/isaac.log" >&2
        exit 1
    fi
    sleep 2
done
[[ $ready_sitl == 1 ]] || { echo "Timed out waiting for SITL ready" >&2; exit 1; }

cat > "$env_file" <<EOF
RUN_DIR=$run
HOST=$(hostname)
QWEN_GPU=$qwen_gpu
SITL_GPU=$sitl_gpu
QWEN_PORT=$port
PX4_INSTANCE=$instance
CONTEXT_TOKENS=$context_tokens
ACTION_TIMEOUT=$action_timeout
QWEN_PID=$qwen_pid
SITL_PID=$sitl_pid
EOF
chmod 600 "$env_file"
trap - ERR

chat_flags=(--context-tokens "$context_tokens" --action-timeout "$action_timeout")
if [[ $move == 1 ]]; then
    chat_flags+=(--allow-motion)
fi
cat <<EOF

=== SU17 Agent Ready ===
  Run dir  : $run
  Qwen     : GPU $qwen_gpu, http://127.0.0.1:$port/v1 (PID $qwen_pid)
  SITL     : GPU $sitl_gpu, PX4 instance $instance (PID $sitl_pid)
  Chat cmd : bash "$run/integrations/chat_5090.sh" "$run" $port demo.jsonl ${chat_flags[*]}
  Stop cmd : bash "$run/integrations/stop_demo.sh" --render "$run"
EOF
