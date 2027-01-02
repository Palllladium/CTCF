#!/usr/bin/env bash
# Independent one-GPU arms, not DDP. Run from a reviewed CTCF checkout.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
: "${EXPECTED_GIT_HEAD:?Set the reviewed commit}" "${GPUS:?One to three free GPU indices}"
: "${CTCF_DATA_DIR:?Set the dataset root}" "${PARENT:?Set the parent checkpoint}"
: "${PARENT_SHA256:?Set the reviewed parent SHA256}" "${IXI_SHA256:?Set the reviewed IXI manifest SHA256}"
py=${PYBIN:-python}
manifest=${IXI_MANIFEST:-$CTCF_DATA_DIR/IXI_paired_v2/manifest.json}
oasis=${OASIS_ROOT:-$CTCF_DATA_DIR/OASIS_L2R_2021_task03/All}
reviewed() {
    [[ $(git rev-parse HEAD) == "$EXPECTED_GIT_HEAD" ]] && git diff --quiet HEAD -- || {
        echo 'Expected a clean tracked tree at the reviewed commit' >&2; return 1;
    }
}
reviewed
read -ra gpu <<< "${GPUS//,/ }"
(( ${#gpu[@]} >= 1 && ${#gpu[@]} <= 3 )) || { echo 'Specify one to three GPUs'; exit 1; }
declare -A seen=()
for id in "${gpu[@]}"; do
    [[ $id =~ ^(0|[1-9][0-9]*)$ && -z ${seen[$id]:-} ]] || { echo "Invalid or repeated GPU: $id"; exit 1; }
    seen[$id]=1
done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=1
exp="ADAPT_$(date -u +%Y%m%dT%H%M%SZ)_$$"
run=results/$exp
mkdir -p results logs
mkdir "$run" "logs/$exp" "$run/exit_codes"
echo "[adapt] $run; GPUs: ${gpu[*]}"
common=(--exp "$exp" --parent "$PARENT" --ixi-manifest "$manifest" --oasis-root "$oasis")
required=(inputs check train_C train_M train_U eval_C eval_M eval_U eval_P summary)
pids=() names=()
finish() {
    local rc=$? pid
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    local status=0
    "$py" -B -m tools.analysis.run_artifacts package --run-root "$run" --include-root "logs/$exp" \
        --prefix "results/exports/$exp" --label ADAPT --git-head "$EXPECTED_GIT_HEAD" \
        --required-steps "${required[@]}" --exit-code "$rc" || status=$?
    (( rc == 0 )) || exit "$rc"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'head=%s\nGPUS=%s\nOASIS=%s\n' "$EXPECTED_GIT_HEAD" "${gpu[*]}" "$oasis" > "$run/run_info.txt"
printf '%s  %s\n' "$PARENT_SHA256" "$PARENT" "$IXI_SHA256" "$manifest" > "$run/inputs.txt"
sha256sum -c "$run/inputs.txt" 2>&1 | tee "$run/inputs.log"
echo 0 > "$run/exit_codes/inputs.txt"

launch() {
    local name=$1 devices=$2 module=$3 arm=$4
    echo "[adapt] START $name GPU=$devices $run/$name.log"
    CUDA_VISIBLE_DEVICES=$devices "$py" -Bu -m "experiments.$module" "${common[@]}" --arm "$arm" \
        > "$run/$name.log" 2>&1 &
    pids+=("$!") names+=("$name")
}
join() {
    local i code name failed=0
    for i in "${!pids[@]}"; do
        name=${names[i]}
        code=0
        wait "${pids[i]}" || code=$?
        unset 'pids[i]'
        echo "$code" > "$run/exit_codes/$name.txt"
        echo "[adapt] $name exit=$code"
        if (( code != 0 )); then tail -n 25 "$run/$name.log"; failed=1; fi
    done
    pids=() names=()
    return "$failed"
}
# NVRTC also needs CUDA headers. Support wheel-only environments without a system toolkit.
nvidia=$("$py" -B -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
if [[ -z ${CUDA_HOME:-} && -z ${CUDA_PATH:-} ]] && ! command -v nvcc >/dev/null; then
    for root in "$nvidia"/cu13 "$nvidia"/cuda_runtime; do
        if [[ -f $root/include/cuda_runtime.h ]]; then export CUDA_HOME=$root; break; fi
    done
fi
for lib in "$nvidia"/cu13/lib "$nvidia"/cuda_nvrtc/lib; do
    if [[ -d $lib ]]; then export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$lib; fi
done
launch check "$(IFS=,; echo "${gpu[*]}")" adapt_evaluation check
join
for stage in train eval; do
    arms=(C M U); module=adapt_ctcf
    if [[ $stage == eval ]]; then arms+=(P); module=adapt_evaluation; fi
    for arm in "${arms[@]}"; do
        reviewed
        launch "${stage}_$arm" "${gpu[${#pids[@]}]}" "$module" "$arm"
        if (( ${#pids[@]} == ${#gpu[@]} )); then join; fi
    done
    if (( ${#pids[@]} )); then join; fi
done
reviewed
launch summary "${gpu[0]}" adapt_evaluation summary
join
cat "$run/summary.json"
