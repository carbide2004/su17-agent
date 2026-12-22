#!/usr/bin/env bash
# Launch only on the selected GPU and in a fresh private run directory.
set -e -o pipefail
shared=0
base_scene=""
scene_args=()
usage() {
    printf 'Usage: %s [--allow-light-load] [--scene ABSOLUTE_USD] [--spawn-xy X Y] [--scene-manifest PATH] [--scene-preset NAME ...] PRIVATE_RUN GPU PX4_INSTANCE SIM_SECONDS [--move [--record]]\n' "$0" >&2
    exit 2
}
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --allow-light-load) shared=1; shift ;;
        --scene) [[ $# -ge 2 && $2 == /* && -f $2 && -r $2 ]] || usage; base_scene=$2; shift 2 ;;
        --spawn-xy) [[ $# -ge 3 ]] || usage; scene_args+=(--spawn-xy "$2" "$3"); shift 3 ;;
        --scene-manifest) [[ $# -ge 2 ]] || usage; scene_args+=(--scene-manifest "$2"); shift 2 ;;
        --scene-preset) [[ $# -ge 2 ]] || usage; scene_args+=(--scene-preset "$2"); shift 2 ;;
        *) usage ;;
    esac
done
if [[ $# != 4 && ! ( $# == 5 && $5 == --move ) && ! ( $# == 6 && $5 == --move && $6 == --record ) ]]; then
    usage
fi
[[ $(id -un) == haowen ]]
case $(hostname) in
    ubuntu-SYS-522GA-NRT) root=/data3/haowen/px4-pegasus ;;
    pro-5000) root=/data2/haowen/px4-pegasus ;;
    ubun) root=/nvme3/haowen/px4-pegasus ;;
    *) exit 2 ;;
esac
cd -- "$1"
run=$(pwd -P)
[[ $run == "$1" && $run == "$root"/runs/su17-agent-* && -O . && ! -L . ]]
[[ $(stat -c '%a' .) == 700 ]]
gpu=$2
instance=$3
seconds=$4
shift 4
movement=()
if [[ $# -ge 1 ]]; then
    movement=(--enable-move-body)
fi
if [[ $# == 2 ]]; then
    movement+=(--record-demo)
fi
[[ $gpu =~ ^[0-7]$ && $instance =~ ^([1-4][0-9]|50)$ && $seconds =~ ^[0-9]{2,3}$ ]]
[[ ! -e /tmp/px4_lock-$instance && ! -L /tmp/px4_lock-$instance && ! -e /tmp/px4-sock-$instance && ! -L /tmp/px4-sock-$instance ]]
for port in "$((4560+instance))" "$((14540+instance))"; do
    [[ -z $(ss -H -ltn "sport = :$port") && -z $(ss -H -lun "sport = :$port") ]]
done
min_free=24576
samples=1
if (( shared )); then
    # Prior warehouse SITL peaked at about 6.5 GiB. Keep at least 2 GiB of headroom.
    min_free=8704
    samples=4
fi
util_sum=0
for ((i=1; i<=samples; ++i)); do
    IFS=, read -r uuid free util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
    uuid=${uuid// /}; free=${free// /}; util=${util// /}
    printf 'GPU %s sample %s: %s%% utilization, %s MiB free\n' "$gpu" "$i" "$util" "$free"
    [[ $uuid == GPU-* && $util =~ ^[0-9]+$ && $free =~ ^[0-9]+$ && $free -ge $min_free ]] || exit 3
    util_sum=$((util_sum+util))
    if (( i < samples )); then sleep 2; fi
done
if (( shared )); then
    (( util_sum < 75 * samples )) || { echo 'GPU is too busy for a shared SITL run' >&2; exit 3; }
else
    (( util_sum == 0 )) || { echo 'GPU is not idle' >&2; exit 3; }
fi
for path in integrations tools d435i.usda integrations/isaac_px4_sitl.py; do
    [[ -O $path && ! -L $path && $(realpath -e "$path") == "$run/$path" ]]
done
scene="$root/cache/warehouse-forklifts-PO2X0K/Assets/Isaac/5.0/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
if [[ -n $base_scene ]]; then
    scene="$base_scene"
fi
release="$root/basalt-0.1.7.3lvQBt/release"
binary="$root/tmp/basalt-stream-build.rIXIc3/bridge-8hQXQT/basalt_stream"
vulkan=/usr/share/vulkan/icd.d/nvidia_icd.json
if [[ $(hostname) == pro-5000 ]]; then
    # No conda and no system NVIDIA Vulkan file here. The binary's library path is the 5090's.
    export PATH="/data2/haowen/isaac-stack/py311/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LD_LIBRARY_PATH="$release/lib"
    vulkan="$root/nvidia_icd.json"
elif [[ $(hostname) == ubun ]]; then
    # A800 server: self-contained py311 and NVIDIA Vulkan ICD in /etc/vulkan/icd.d.
    export PATH="/nvme3/haowen/isaac-stack/py311/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LD_LIBRARY_PATH="$release/lib"
    vulkan=/etc/vulkan/icd.d/nvidia_icd.json
else
    source /data3/haowen/isaac-stack/bin/isaac-env.sh
fi
export PYTHONPATH="$root/isaac-python-overlay:$root/src/PegasusSimulator/extensions/pegasus.simulator"
export CUDA_VISIBLE_DEVICES="$uuid" VK_DRIVER_FILES="$vulkan" VK_ICD_FILENAMES="$vulkan" MAVLINK20=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
umask 077
# Keep Kit and all writable caches out of previous runs and shared state.
mkdir "$run/state"
mkdir "$run/state/kit" "$run/state/cache" "$run/state/data" "$run/state/config" "$run/state/runtime" "$run/state/warp" "$run/state/tmp" "$run/state/home"
export HOME="$run/state/home" TMPDIR="$run/state/tmp"
export XDG_CACHE_HOME="$run/state/cache" XDG_DATA_HOME="$run/state/data"
export XDG_CONFIG_HOME="$run/state/config" XDG_RUNTIME_DIR="$run/state/runtime" WARP_CACHE_PATH="$run/state/warp"
ulimit -c 0
if (( ${#scene_args[@]} )); then
    printf '%s\n' "${scene_args[@]}" > "$run/scene-args.txt"
fi
printf 'Run %s; launcher PID %s; GPU %s; PX4 instance %s; %s simulation seconds\n' "$run" "$$" "$gpu" "$instance" "$seconds"
set -o noclobber
# The bridge requests PX4 landing before the outer watchdog can interrupt it.
exec timeout --signal=INT --kill-after=25s 1920s python -B integrations/isaac_px4_sitl.py \
    --tools-dir "$run/tools" --run-dir "$run/mailbox" --output "$run/test" --seconds "$seconds" --wall-seconds 1740 \
    --gpu "$gpu" --instance "$instance" --scene "$scene" --asset "$run/d435i.usda" \
    --experience "$root/bin/pegasus-headless.kit" --portable-root "$run/state/kit" \
    --px4 "$root/src/PX4-archive" --basalt-stream "$binary" \
    --basalt-template "$release/data/euroc_ds_calib.json" --basalt-config "$release/data/euroc_config.json" \
    "${scene_args[@]}" "${movement[@]}" > "$run/isaac.log" 2>&1
