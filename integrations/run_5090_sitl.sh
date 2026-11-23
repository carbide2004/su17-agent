#!/usr/bin/env bash
# Launch only with an explicitly selected idle GPU and a fresh private run directory.
set -e -o pipefail
[[ $# == 4 && $(hostname) == ubuntu-SYS-522GA-NRT && $(id -un) == haowen ]]
root=/data3/haowen/px4-pegasus
cd -- "$1"
run=$(pwd -P)
[[ $run == "$1" && $run == "$root"/runs/su17-agent-* && -O . && ! -L . ]]
[[ $(stat -c '%a' .) == 700 ]]
gpu=$2
instance=$3
seconds=$4
[[ $gpu =~ ^[0-7]$ && $instance =~ ^(3[0-9]|4[0-9]|50)$ && $seconds =~ ^[0-9]{2,3}$ ]]
[[ ! -e /tmp/px4_lock-$instance && ! -L /tmp/px4_lock-$instance && ! -e /tmp/px4-sock-$instance && ! -L /tmp/px4-sock-$instance ]]
for port in "$((4560+instance))" "$((14540+instance))"; do
    [[ -z $(ss -H -ltn "sport = :$port") && -z $(ss -H -lun "sport = :$port") ]]
done
IFS=, read -r uuid free util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
uuid=${uuid// /}; free=${free// /}; util=${util// /}
[[ $uuid == GPU-* && $util == 0 && $free =~ ^[0-9]+$ && $free -ge 24576 ]]
for path in integrations tools d435i.usda integrations/isaac_px4_sitl.py; do
    [[ -O $path && ! -L $path && $(realpath -e "$path") == "$run/$path" ]]
done
scene="$root/cache/warehouse-forklifts-PO2X0K/Assets/Isaac/5.0/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
release="$root/basalt-0.1.7.3lvQBt/release"
binary="$root/tmp/basalt-stream-build.rIXIc3/bridge-8hQXQT/basalt_stream"
source /data3/haowen/isaac-stack/bin/isaac-env.sh
export PYTHONPATH="$root/isaac-python-overlay:$root/src/PegasusSimulator/extensions/pegasus.simulator"
export CUDA_VISIBLE_DEVICES="$uuid" VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json MAVLINK20=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export XDG_CACHE_HOME="$root/state/xdg/cache" XDG_DATA_HOME="$root/state/xdg/data"
export XDG_CONFIG_HOME="$root/state/xdg/config" XDG_RUNTIME_DIR="$root/state/xdg/runtime" WARP_CACHE_PATH="$root/state/warp"
umask 077
ulimit -c 0
printf 'Run %s; GPU %s; PX4 instance %s; %s simulation seconds\n' "$run" "$gpu" "$instance" "$seconds"
set -o noclobber
exec timeout --signal=INT --kill-after=15s 1200s python -B integrations/isaac_px4_sitl.py \
    --tools-dir "$run/tools" --run-dir "$run/mailbox" --output "$run/test" --seconds "$seconds" \
    --gpu "$gpu" --instance "$instance" --scene "$scene" --asset "$run/d435i.usda" \
    --experience "$root/bin/pegasus-headless.kit" --portable-root "$root/state/kit" \
    --px4 "$root/src/PX4-archive" --basalt-stream "$binary" \
    --basalt-template "$release/data/euroc_ds_calib.json" --basalt-config "$release/data/euroc_config.json" \
    > "$run/isaac.log" 2>&1
