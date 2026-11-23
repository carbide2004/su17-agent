#!/usr/bin/env bash
# Run the image preflight before allocating the simulator card.
set -euo pipefail
[[ $# == 6 && $(hostname) == ubuntu-SYS-522GA-NRT && $(id -un) == haowen ]]
base=/data3/haowen/px4-pegasus/runs
model_run=$1
run=$2
smoke_image=$3
port=$4
model_gpu=$5
sitl_gpu=$6
[[ $model_gpu != "$sitl_gpu" && $port =~ ^[0-9]{4,5}$ ]]
[[ ( $model_run == "$base"/su17-model-* || $model_run == "$base"/iris-model-* ) && $run == "$base"/su17-agent-task-pair-* && ( $smoke_image == "$base"/su17-agent-*/mailbox/frames/*/rgb.jpg || $smoke_image == "$base"/iris-agent-*/mailbox/frames/*/rgb.jpg ) ]]
for dir in "$model_run" "$run"; do
    [[ $(realpath -e "$dir") == "$dir" && -d $dir && -O $dir && $(stat -c '%a' "$dir") == 700 ]]
done
[[ $(realpath -e "$smoke_image") == "$smoke_image" && -f $smoke_image && -O $smoke_image ]]
cd "$run"
umask 077
set -o noclobber
sim_pid=''
model_pid=''
cleanup(){
    for child in "$sim_pid" "$model_pid"; do
        [[ -n $child ]] || continue
        if kill -0 "$child" 2>/dev/null; then kill -INT "$child" 2>/dev/null || true; fi
        wait "$child" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

bash integrations/serve_5090_qwen.sh "$model_run" "$model_gpu" "$port" & model_pid=$!
ready=0
for ((i=0;i<210;i++)); do
    kill -0 "$model_pid" 2>/dev/null || { wait "$model_pid"; exit 1; }
    if curl -fsS --max-time 1 -o /dev/null "http://127.0.0.1:$port/health" 2>/dev/null; then ready=1; break; fi
    sleep 2
done
[[ $ready == 1 ]] || { echo 'Qwen did not become ready' >&2; exit 1; }
[[ -f $model_run/api-key && -O $model_run/api-key && ! -L $model_run/api-key ]]
IFS= read -r SU17_QWEN_API_KEY < "$model_run/api-key"
export SU17_QWEN_API_KEY
PYTHONPATH="$run" /usr/bin/python3 -B integrations/qwen_smoke.py "$smoke_image" qwen-smoke.json --endpoint "http://127.0.0.1:$port/v1"

instance=''
for ((i=41;i<=50;i++)); do
    [[ ! -e /tmp/px4_lock-$i && ! -L /tmp/px4_lock-$i && ! -e /tmp/px4-sock-$i && ! -L /tmp/px4-sock-$i ]] || continue
    [[ -z $(ss -H -ltn "sport = :$((4560+i))") && -z $(ss -H -lun "sport = :$((14540+i))") ]] || continue
    instance=$i; break
done
[[ -n $instance ]] || { echo 'No unused PX4 instance' >&2; exit 1; }
bash integrations/run_5090_sitl.sh "$run" "$sitl_gpu" "$instance" 120 & sim_pid=$!
for ((i=0;i<200;i++)); do
    [[ -d mailbox ]] && break
    kill -0 "$sim_pid" 2>/dev/null || { wait "$sim_pid"; exit 1; }
    sleep .25
done
bash integrations/run_task_pair.sh "$run" "$port"
/usr/bin/python3 -B integrations/verify_task_pair.py "$run" task-pair-report.json
wait "$sim_pid"; sim_pid=''
/usr/bin/python3 -B tools/vio_verify_camera_rate.py test stereo-rate.json --seconds 120
