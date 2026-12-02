#!/usr/bin/env bash
# Run one approved course task inside a wall-clock-limited Linux cgroup.
set -euo pipefail
umask 077

if [[ $# -ne 4 || ! $1 =~ ^[a-f0-9]{40}$ ]]; then
    printf 'usage: %s FULL_GIT_SHA TASK CPUSET GPU_UUIDS_OR_DASH\n' "$0" >&2
    exit 2
fi
sha=$1
task=$2
cpus=$3
gpu_list=$4
case "$task" in
    headlines_ctr_clean)
        [[ $gpu_list =~ ^GPU-[0-9a-f-]+,GPU-[0-9a-f-]+$ && ${gpu_list%,*} != "${gpu_list#*,}" ]]
        num_gpus=2
        extra=()
        ;;
    in_vehicle_coupon_recommendation)
        [[ $gpu_list == - ]]
        gpu_list=''
        num_gpus=0
        extra=(--trust-pickle)
        ;;
    *) printf 'unknown deployed task: %s\n' "$task" >&2; exit 2 ;;
esac

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
deploy_dir=$(dirname "$source_dir")
cd "$source_dir"
test "$(basename "$deploy_dir")" = "$sha"
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git status --porcelain)"
source "$deploy_dir/config/environment.sh"
export PYTHONPATH="$source_dir/core:$source_dir/adapter" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu_list"
logical_cpus=$(taskset -c "$cpus" "$SUPERAGENT_PYTHON" -c 'import os; print(len(os.sched_getaffinity(0)))')
test "$logical_cpus" -ge 8
(cd "$deploy_dir/data" && sha256sum --strict --status -c "$deploy_dir/config/data.sha256")
systemctl --user show-environment >/dev/null

run_dir="$deploy_dir/runs/$task"
mkdir "$run_dir"
export TMPDIR="$run_dir/tmp"
mkdir "$TMPDIR"
set -C
exec > "$run_dir/entry.log" 2>&1

# Leave 30 minutes outside Core for UI preparation and delivery collection.
# Core reserves 900 seconds of its own budget for model publication.
cmd=(taskset -c "$cpus" bash adapter/scripts/course_ui.sh
    --folder "$deploy_dir/data/$task" --workspace "$run_dir/jobs"
    --core-config core/configs/course_final_19cny.yaml --time-limit-secs 84600
    --yes --no-evaluate --num-gpus "$num_gpus" --num-cpus "$logical_cpus"
    --parallel 4 "${extra[@]}")
scope=(systemd-run --user --scope --quiet --unit "superagent-${sha:0:12}-$task"
    -p RuntimeMaxSec=86390s -p TimeoutStopSec=10s -p KillMode=control-group)
start=$(date -u +%s)
printf '%s\n' "$start" > "$run_dir/start"
printf 'utc=%s sha=%s gpu=%s cpus=%s\n' "$(date -u +%FT%TZ)" "$sha" "$gpu_list" "$cpus"
printf '%q ' "${scope[@]}" "${cmd[@]}"
printf '\n'
set +e
"${scope[@]}" "${cmd[@]}"
rc=$?
set -e
finish=$(date -u +%s)
printf 'exit=%s started_epoch=%s finished_epoch=%s elapsed_seconds=%s\n' \
    "$rc" "$start" "$finish" "$((finish-start))" | tee "$run_dir/exit.tmp"
mv -T "$run_dir/exit.tmp" "$run_dir/exit"
exit "$rc"
