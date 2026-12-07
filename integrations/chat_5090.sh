#!/usr/bin/env bash
# Wrap only the Agent CLI, so the operator can interrupt it while Qwen is working.
set -euo pipefail
if [[ $# -lt 3 ]]; then
    printf 'Usage: %s PRIVATE_SITL_RUN QWEN_PORT NEW_AUDIT_NAME [CLI_ARGS ...]\n' "$0" >&2
    exit 2
fi
[[ $(id -un) == haowen ]]
case $(hostname) in
    ubuntu-SYS-522GA-NRT) base=/data3/haowen/px4-pegasus/runs; model="$base/iris-model-cu129-SCitvO" ;;
    pro-5000) base=/data2/haowen/px4-pegasus/runs; model="$base/su17-model-cu129" ;;
    ubun) base=/nvme3/haowen/px4-pegasus/runs; model="$base/su17-model-a800" ;;
    *) exit 2 ;;
esac
run=$1
port=$2
audit=$3
shift 3
[[ $run == "$base"/su17-agent-* && $(realpath -e "$run") == "$run" && -O $run && $(stat -c '%a' "$run") == 700 ]]
[[ $port =~ ^[0-9]{4,5}$ && $port -ge 1024 && $port -le 65535 && $audit =~ ^[a-zA-Z0-9_-]+\.jsonl$ ]]
[[ -d $run/mailbox && ! -L $run/mailbox && -O $run/mailbox ]]
[[ -x $model/venv/bin/python && -f $model/api-key && ! -L $model/api-key && -O $model/api-key && $(stat -c '%a' "$model/api-key") == 600 ]]
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ $root == "$run" ]]
cd "$root"
umask 077
IFS= read -r SU17_QWEN_API_KEY < "$model/api-key"
export SU17_QWEN_API_KEY
# Reuse the installed model interpreter; -B prevents updates to bytecode caches.
exec "$model/venv/bin/python" -B -m su17_agent "$@" --exchange "$run/mailbox" --audit "$run/$audit" \
    --endpoint "http://127.0.0.1:$port/v1" --model su17-qwen
