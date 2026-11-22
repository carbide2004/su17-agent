#!/usr/bin/env bash
# Run two independent natural-language tasks against the same ready SITL session.
set -euo pipefail
if [[ $# != 2 || ! $2 =~ ^[0-9]{4,5}$ ]]; then
    printf 'Usage: %s PRIVATE_SITL_RUN QWEN_PORT\n' "$0" >&2
    exit 2
fi
run=$(realpath -e "$1")
[[ -d $run && -O $run && ! -L $1 && $(stat -c '%a' "$run") == 700 ]]
[[ -d $run/mailbox && -O $run/mailbox && ! -L $run/mailbox ]]
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
umask 077
base=(python3 -B -m iris_agent --exchange "$run/mailbox" --endpoint "http://127.0.0.1:$2/v1"
      --no-thinking --constrained-json --wait-ready 480 --task-timeout 300 --model-timeout 70 --body-timeout 55
      --model-calls 12)
search_status=0
turn_status=0
"${base[@]}" --audit "$run/search.jsonl" --task '在当前可观察的范围内找一辆叉车。找到后，给我它的位置和离相机的大致距离，附上机载图。' || search_status=$?
"${base[@]}" --turns 1 --audit "$run/turn.jsonl" --task '保持位置，向左转约 20 度。等转向完成后拍一张新图给我，告诉我现在画面里有什么。' || turn_status=$?
[[ $search_status == 0 && $turn_status == 0 ]]
