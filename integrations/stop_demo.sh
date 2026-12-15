#!/usr/bin/env bash
# One-command wrap-up for SU17 Agent:
#   1) Trigger normal SITL landing (land.request) and verify SITL_DISARMED + report.json
#   2) Stop Qwen vLLM cleanly (unless --keep-qwen)
#   3) Run offline collision check (check_collision.py) if poses.csv exists
#   4) Optionally render + compose captioned demo.mp4 (--render)
#   5) Print GPU release status
set -euo pipefail

do_render=0
keep_qwen=0
stride=2
render_gpu=""

usage() {
    cat >&2 <<'EOF'
Usage: stop_demo.sh [OPTIONS] PRIVATE_RUN
Options:
  --render                After landing, render footage and compose demo.mp4
  --stride N              Frame stride for render_flight.py (default: 2, 15 Hz)
  --render-gpu G          Explicit GPU 0-7 for rendering (default: auto-pick idle)
  --keep-qwen             Keep Qwen vLLM running (only land SITL)
  -h, --help              Show this help
EOF
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --render) do_render=1; shift ;;
        --stride) stride=${2:?}; shift 2 ;;
        --render-gpu) render_gpu=${2:?}; shift 2 ;;
        --keep-qwen) keep_qwen=1; shift ;;
        -h|--help) usage ;;
        --*) usage ;;
        *) break ;;
    esac
done
[[ $# == 1 ]] || usage
[[ $(id -un) == haowen ]] || { echo "Must run as haowen" >&2; exit 1; }

case $(hostname) in
    ubuntu-SYS-522GA-NRT) root=/data3/haowen/px4-pegasus; py=/data3/haowen/isaac-stack/py311/bin/python ;;
    pro-5000) root=/data2/haowen/px4-pegasus; py=/data2/haowen/isaac-stack/py311/bin/python ;;
    ubun) root=/nvme3/haowen/px4-pegasus; py=/nvme3/haowen/isaac-stack/py311/bin/python ;;
    *) echo "Unsupported host: $(hostname)" >&2; exit 2 ;;
esac

cd -- "$1"
run=$(pwd -P)
[[ $run == "$root"/runs/su17-agent-* && -O . && ! -L . && $(stat -c '%a' .) == 700 ]] || {
    echo "Invalid PRIVATE_RUN: $run" >&2
    exit 2
}

if [[ -f "$run/demo-session.env" ]]; then
    # shellcheck disable=SC1090
    source "$run/demo-session.env"
fi

echo "[1/4] Landing SITL cleanly..."
if [[ ! -f "$run/land.request" ]]; then
    (set -o noclobber; : > "$run/land.request") || true
fi
if [[ -n "${SITL_PID:-}" ]]; then
    for _ in $(seq 1 120); do
        if ! kill -0 "$SITL_PID" 2>/dev/null; then
            break
        fi
        sleep 2
    done
    if kill -0 "$SITL_PID" 2>/dev/null; then
        echo "WARNING: SITL PID $SITL_PID still alive after 240s!" >&2
    fi
fi

# Verify normal landing evidence per ISAAC_PX4.md
land_ok=0
if [[ -f "$run/isaac.log" ]] && grep -q "SITL_DISARMED" "$run/isaac.log"; then
    grep "SITL_DISARMED" "$run/isaac.log" | tail -n 1
    if [[ -f "$run/test/report.json" ]] && "$py" -c 'import json, sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r.get("land_exit")==0 and r.get("disarmed_at_end") is True and not r.get("abort_reason") and (r.get("landing_check") or {}).get("clear") is True else 1)' "$run/test/report.json"; then
        land_ok=1
        echo "  Landing verified: land_exit=0, disarmed_at_end=true"
    fi
fi
if [[ $land_ok == 0 ]]; then
    echo "  WARNING: Landing could not be confirmed from isaac.log / test/report.json!" >&2
fi

echo "[2/4] Stopping Qwen vLLM..."
if [[ $keep_qwen == 0 ]]; then
    if [[ -n "${QWEN_PID:-}" ]] && kill -0 "$QWEN_PID" 2>/dev/null; then
        kill -INT "$QWEN_PID" 2>/dev/null || true
    fi
    if [[ -n "${QWEN_PORT:-}" ]]; then
        pids=$(pgrep -u haowen -f "vllm.*--port ${QWEN_PORT}|serve_5090_qwen.* ${QWEN_PORT} " || true)
        if [[ -n "$pids" ]]; then
            kill -INT $pids 2>/dev/null || true
        fi
    fi
    for _ in $(seq 1 20); do
        alive=0
        if [[ -n "${QWEN_PID:-}" ]] && kill -0 "$QWEN_PID" 2>/dev/null; then alive=1; fi
        if [[ -n "${QWEN_PORT:-}" ]] && [[ -n $(pgrep -u haowen -f "vllm.*--port ${QWEN_PORT}" || true) ]]; then alive=1; fi
        [[ $alive == 0 ]] && break
        sleep 1
    done
    echo "  Qwen stopped."
else
    echo "  Kept Qwen running (--keep-qwen)."
fi

collision_ok=0
echo "[3/4] Running offline collision check..."
if [[ -f "$run/test/poses.csv" && -f "$run/integrations/check_collision.py" ]]; then
    if "$py" -B "$run/integrations/check_collision.py" --poses "$run/test/poses.csv" --json "$run/test/collision-report.json"; then
        collision_ok=1
        echo "  Collision check PASSED."
    else
        echo "  Collision check failed or unverified (see $run/test/collision-report.json)." >&2
    fi
else
    echo "  Skipped (poses.csv or check_collision.py not found)."
fi

echo "[4/4] Post-flight render..."
if [[ $do_render == 1 ]]; then
    if [[ ! -f "$run/test/poses.csv" ]]; then
        echo "  Cannot render: $run/test/poses.csv missing (was --record enabled?)" >&2
        exit 1
    fi
    if [[ -z "$render_gpu" ]]; then
        render_gpu=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
            | awk -F',' '{gsub(/ /,""); if ($2+0 == 0 && $3+0 >= 8704) {print $1; exit}}')
        [[ -n "$render_gpu" ]] || { echo "No idle GPU available for rendering" >&2; exit 3; }
    fi
    out_name="video"
    if [[ -e "$run/$out_name" ]]; then
        out_name="video_$(date +%H%M%S)"
    fi
    echo "  Rendering $out_name + demo.mp4 on GPU $render_gpu (stride=$stride)..."
    bash "$run/integrations/render_flight.sh" --compose demo.mp4 "$run" "$render_gpu" "$out_name" --stride "$stride"
    ls -lh "$run/demo.mp4"
else
    echo "  Skipped (pass --render to render footage and compose demo.mp4)."
fi

echo "=== GPU status ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
exit $(( land_ok == 1 && collision_ok == 1 ? 0 : 1 ))
