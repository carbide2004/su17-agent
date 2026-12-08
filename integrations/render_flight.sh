#!/usr/bin/env bash
# Render footage of a finished flight (and optionally compose demo.mp4):
#   render_flight.sh [--compose [OUT.mp4]] PRIVATE_RUN GPU NEW_OUTPUT_NAME [render_flight.py options]
set -e -o pipefail
compose_out=""
if [[ ${1:-} == --compose ]]; then
    shift
    if [[ $# -ge 4 && $1 == *.mp4 ]]; then
        compose_out=$1
        shift
    else
        compose_out=demo.mp4
    fi
fi
[[ $# -ge 3 ]] || { printf 'Usage: %s [--compose [OUT.mp4]] PRIVATE_RUN GPU NEW_OUTPUT_NAME [options]\n' "$0" >&2; exit 2; }
[[ $(id -un) == haowen ]]
case $(hostname) in
    ubuntu-SYS-522GA-NRT)
        root=/data3/haowen/px4-pegasus
        isaac_bin=/data3/haowen/isaac-stack/py311/bin
        vulkan=/usr/share/vulkan/icd.d/nvidia_icd.json ;;
    pro-5000)
        root=/data2/haowen/px4-pegasus
        isaac_bin=/data2/haowen/isaac-stack/py311/bin
        vulkan="$root/nvidia_icd.json" ;;
    ubun)
        root=/nvme3/haowen/px4-pegasus
        isaac_bin=/nvme3/haowen/isaac-stack/py311/bin
        vulkan=/etc/vulkan/icd.d/nvidia_icd.json ;;
    *) exit 2 ;;
esac
cd -- "$1"
run=$(pwd -P)
[[ $run == "$root"/runs/su17-agent-* && -O . && $(stat -c '%a' .) == 700 ]]
gpu=$2
name=$3
shift 3
[[ $gpu =~ ^[0-7]$ && $name =~ ^[a-z0-9_-]+$ && -f test/poses.csv ]]
IFS=, read -r uuid free < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
uuid=${uuid// /}; free=${free// /}
[[ $uuid == GPU-* && $free -ge 8704 ]]
export PATH="$isaac_bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VK_DRIVER_FILES="$vulkan" VK_ICD_FILENAMES="$vulkan" MAVLINK20=1
export PYTHONPATH="$root/isaac-python-overlay:$root/src/PegasusSimulator/extensions/pegasus.simulator"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
umask 077
# Shader caches are kept between renders of the same run.
state="$run/state-render"
mkdir -p "$state"/{kit,cache,data,config,runtime,warp,tmp,home}
export HOME="$state/home" TMPDIR="$state/tmp" XDG_CACHE_HOME="$state/cache" XDG_DATA_HOME="$state/data"
export XDG_CONFIG_HOME="$state/config" XDG_RUNTIME_DIR="$state/runtime" WARP_CACHE_PATH="$state/warp"
ulimit -c 0
scene_args=()
if [[ -f "$run/scene-args.txt" ]]; then
    mapfile -t scene_args < "$run/scene-args.txt"
fi
set -o noclobber
timeout --signal=INT --kill-after=25s 7200s python -B integrations/render_flight.py \
    --scene "$root/cache/warehouse-forklifts-PO2X0K/Assets/Isaac/5.0/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd" \
    --asset "$run/d435i.usda" --experience "$root/bin/pegasus-headless.kit" --portable-root "$state/kit" \
    --tools-dir "$run/tools" --poses "$run/test/poses.csv" --output "$run/$name" --gpu "$gpu" "${scene_args[@]}" "$@" > "$run/$name.log" 2>&1
if [[ -n "$compose_out" ]]; then
    python -B integrations/compose_demo.py "$run" "$run/$name" "$run/$compose_out" >> "$run/$name.log" 2>&1
fi
