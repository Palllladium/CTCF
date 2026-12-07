#!/usr/bin/env bash
# Paired IXI contrasts, frozen consensus and follow-up diagnostics.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MODE="${1:-start}"
RUN_ID="${2:-B_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid RUN_ID"; exit 1; }
RUN="${CONTRASTS_ROOT:-results/contrasts}/$RUN_ID"
WORKFLOW="${WORKFLOW:-$(cat "$RUN/workflow.txt" 2>/dev/null || echo selective_t2)}"
[[ "$WORKFLOW" = selective_t2 || "$WORKFLOW" = syn || "$WORKFLOW" = source_t2 || "$WORKFLOW" = morphology || "$WORKFLOW" = seqvp || "$WORKFLOW" = seqvp_long ]] || { echo "Unknown WORKFLOW"; exit 1; }
if [ "$MODE" = stop ]; then
    [ -f "$RUN/runner.pid" ] || { echo "No matching live runner; no process was stopped."; exit 0; }
    read -r pid < "$RUN/runner.pid"
    if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -Fq "contrasts.sh _work $RUN_ID" &&
       [ "$(ps -o pgid= -p "$pid" | tr -d ' ')" = "$pid" ]; then
        kill -TERM -- "-$pid"
        echo "Stop requested; wait for the final package before resuming."
    else
        echo "No matching live runner; no process was stopped."
    fi
    exit 0
fi
: "${EXPECTED_GIT_HEAD:?Set the reviewed commit SHA}"
HEAD="$(git rev-parse HEAD)"
[ "$HEAD" = "$EXPECTED_GIT_HEAD" ] && git diff --quiet HEAD -- || { echo "Unexpected/modified HEAD"; exit 1; }
if [ "$MODE" != _work ]; then
    case "$MODE" in
        start) [ ! -e "$RUN" ] || { echo "RUN_ID exists; use resume"; exit 1; } ;;
        resume) [ -f "$RUN/head.txt" ] || { echo "Unknown RUN_ID"; exit 1; } ;;
        *) echo "Usage: contrasts.sh [start|resume|stop] [RUN_ID]"; exit 1 ;;
    esac
    mkdir -p "$RUN"
    if [ -f "$RUN/workflow.txt" ]; then
        [ "$(cat "$RUN/workflow.txt")" = "$WORKFLOW" ] || { echo "Changed workflow"; exit 1; }
    else echo "$WORKFLOW" > "$RUN/workflow.txt"; fi
    LOG="$RUN/runner_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
    nohup setsid bash tools/runners/train/contrasts.sh _work "$RUN_ID" > "$LOG" 2>&1 < /dev/null &
    echo "PID=$! RUN_ID=$RUN_ID LOG=$LOG"
    exit 0
fi
exec 9> "$RUN/.lock"
flock -n 9 || { echo "RUN_ID already active"; exit 1; }
if [ -f "$RUN/head.txt" ]; then
    [ "$(cat "$RUN/head.txt")" = "$HEAD" ] || { echo "RUN_ID belongs to another HEAD"; exit 1; }
else
    echo "$HEAD" > "$RUN/head.txt"
fi
PY="${PYBIN:-/data/mooncake/P/envs/ctcf/bin/python}"
PARENT="${PARENT_CHECKPOINT:-results/CALIBRATION_20261029T035516Z_78301dd6d80c_mamba294/ckpt/last.pth}"
MANIFEST="${IXI_MANIFEST:-}"
read -r -a GPU <<< "${GPUS:-0 1 2 3}"
ATTEMPT="$(date -u +%Y%m%dT%H%M%SZ)_$$"
LOGS="$RUN/logs/$ATTEMPT"
mkdir -p "$LOGS" "$RUN/exit_codes"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$RUN/status.txt"; }
bind() {
    local digest
    digest="$(sha256sum "$2" | cut -d ' ' -f 1)" || return 1
    if [ -f "$RUN/$1.sha256" ]; then
        [ "$(cat "$RUN/$1.sha256")" = "$digest" ] || { echo "Changed $1"; return 1; }
    else echo "$digest" > "$RUN/$1.sha256"; fi
}
REQUIRED=(pretests prepare calibrate premise summary)
if [[ "$WORKFLOW" = syn ]]; then REQUIRED=(pretests prepare smoke discovery_decision summary); fi
if [[ "$WORKFLOW" = source_t2 ]]; then REQUIRED=(pretests prepare predictors manifest_ready summary); fi
if [[ "$WORKFLOW" = morphology ]]; then REQUIRED=(pretests prepare smoke_OASIS smoke_LPBA summary); fi
if [[ "$WORKFLOW" = seqvp || "$WORKFLOW" = seqvp_long ]]; then REQUIRED=(pretests prepare smoke summary); fi
finish() {
    local code=$? includes=() arm
    trap - EXIT INT
    trap '' TERM
    if [ "$(ps -o pgid= -p $$ | tr -d ' ')" = "$$" ]; then kill -TERM -- "-$$" 2>/dev/null || true; fi
    wait 2>/dev/null || true
    for arm in "logs/${RUN_ID}"_* "results/${RUN_ID}"_* "results/lumir/${RUN_ID}"_*/attempts/* "results/lumir/${RUN_ID}"_*/certified_lumir25; do [ ! -d "$arm" ] || includes+=(--include-root "$arm"); done
    "$PY" -m tools.analysis.run_artifacts package --run-root "$RUN" --prefix "results/exports/${RUN_ID}__$ATTEMPT" \
        --git-head "$HEAD" --exit-code "$code" --label "CONTRASTS" \
        --required-steps "${REQUIRED[@]}" "${includes[@]}" || { [ "$code" != 0 ] || code=1; }
    rm -f "$RUN/runner.pid"
    exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "$$" > "$RUN/runner.pid"
log "RUN_ID=$RUN_ID HEAD=$HEAD GPUS=${GPU[*]} PID=$$ MANIFEST=$MANIFEST"
declare -A seen=()
for gpu in "${GPU[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ ]] && [ -z "${seen[$gpu]:-}" ] || { echo "Invalid/duplicate GPU: $gpu"; exit 1; }
    seen[$gpu]=1
done
if [[ "$WORKFLOW" = selective_t2 ]]; then bind parent "$PARENT"; fi
"$PY" -c 'import shutil,sys; sys.exit(shutil.disk_usage(sys.argv[2]).free < int(sys.argv[1])*1024**3)' "${MIN_FREE_GIB:-20}" "$RUN"

job() {
    local task=$1 gpu=$2 code=0; shift 2
    if [[ "$task" != prepare && "$task" != preflight && "$task" != summary ]] && [ "$(cat "$RUN/exit_codes/$task.txt" 2>/dev/null || true)" = 0 ]; then log "SKIP $task (completed)"; return 0; fi
    log "START $task GPU=$gpu LOG=$LOGS/$task.log"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$@" > "$LOGS/$task.log" 2>&1 || code=$?
    echo "$code" > "$RUN/exit_codes/$task.txt"
    if [ "$code" = 0 ]; then log "PASS $task"; else log "ERROR $task (exit $code)"; fi
    return "$code"
}
if [[ "$WORKFLOW" != selective_t2 ]]; then export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SYN_THREADS:-4}"; fi
if [ "${PRETESTS:-1}" = 1 ]; then
    TESTS=(tools/analysis/tests/contrasts/test_contrast_t2_pilot.py)
    if [[ "$WORKFLOW" = syn ]]; then TESTS=(tools/analysis/tests/contrasts/test_contrast_syn.py); fi
    if [[ "$WORKFLOW" = source_t2 ]]; then TESTS=(tools/analysis/tests/contrasts/test_contrast_t2_source.py); fi
    if [[ "$WORKFLOW" = morphology ]]; then TESTS=(tools/analysis/tests/contrasts/test_morphology.py); fi
    if [[ "$WORKFLOW" = seqvp || "$WORKFLOW" = seqvp_long ]]; then TESTS=(tools/analysis/tests/contrasts/test_seqvp.py); fi
    job pretests "" "$PY" -m pytest -q "${TESTS[@]}" \
        tools/analysis/tests/test_run_artifacts.py::RunArtifactsTest::test_failed_run_can_be_packaged_without_site_packages
else echo 0 > "$RUN/exit_codes/pretests.txt"; log "SKIPPED pretests: PRETESTS=0"; fi
n=${#GPU[@]}
[[ "$n" = 4 || "$n" = 8 ]] || { log "Selective T2 requires 4 or 8 GPUs"; exit 1; }
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
if [[ "$WORKFLOW" = seqvp || "$WORKFLOW" = seqvp_long ]]; then
    export SEQVP_ROOT="${SEQVP_ROOT:-/data/mooncake/P/seq_vp_3d}"
    : "${SEQVP_PY:?Set the absolute SeqVP Python path}"
    cmd=("$PY" -m experiments.contrast_seqvp)
    opts=(--out "$RUN" --source "${SOURCE_RUN:-${CONTRASTS_ROOT:-results/contrasts}/BMORPH_20261204T104856Z}")
    if [[ "$WORKFLOW" = seqvp_long ]]; then
        cmd=("$PY" -m experiments.contrast_seqvp_long)
        opts=(--out "$RUN" --source "${SOURCE_RUN:-${CONTRASTS_ROOT:-results/contrasts}/BSEQ_20261206T164615Z}")
    fi
    job prepare "" "${cmd[@]}" prepare "${opts[@]}"
    job smoke "${GPU[0]}" "${cmd[@]}" evaluate "${opts[@]}" --smoke
    pids=()
    for ((slot=0;slot<n;slot++)); do
        (for ((i=slot;i<8;i+=n)); do
            job "seqvp_$i" "${GPU[$slot]}" "${cmd[@]}" evaluate "${opts[@]}" --lane "$i" || exit 1
        done) & pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ "$failed" = 0 ]] || exit 1
    job summary "" "${cmd[@]}" summary "${opts[@]}"
    log "FINISHED exit=0"
    exit 0
fi
if [[ "$WORKFLOW" = morphology ]]; then
    cmd=("$PY" -m experiments.contrast_morphology)
    opts=(--out "$RUN" --source "${SOURCE_RUN:-${CONTRASTS_ROOT:-results/contrasts}/BF_20261125T151419Z}"
          --external-manifest "${LPBA_MANIFEST:-/data/mooncake/P/LPBA40_prepared/manifest.json}"
          --oasis-root "${OASIS_ALL_ROOT:-/data/mooncake/P/OASIS_L2R_2021_task03/All}")
    job prepare "" "${cmd[@]}" prepare "${opts[@]}"
    for ds in OASIS LPBA; do
        job "smoke_$ds" "${GPU[0]}" "${cmd[@]}" evaluate "${opts[@]}" --dataset "$ds" --smoke
    done
    pids=()
    for ((slot=0;slot<n;slot++)); do
        (
            for ((i=slot;i<8;i+=n)); do
                for ds in OASIS LPBA; do
                    job "score_${ds}_$i" "${GPU[$slot]}" "${cmd[@]}" evaluate "${opts[@]}" --dataset "$ds" --lane "$i" || exit 1
                done
            done
        ) & pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ "$failed" = 0 ]] || exit 1
    job summary "" "${cmd[@]}" summary "${opts[@]}"
    log "FINISHED exit=0"
    exit 0
fi
if [[ "$WORKFLOW" = source_t2 ]]; then
    root="${CONTRASTS_ROOT:-results/contrasts}"
    cmd=("$PY" -m experiments.contrast_t2_source)
    opts=(--out "$RUN" --manifest "$MANIFEST" --checkpoint "$PARENT"
          --source "${SOURCE_RUN:-$root/BF_20261125T151419Z}" --bsyn "${BSYN_RUN:-$root/BSYN_20261128T194721Z}"
          --bw "${BW_RUN:-$root/BW_20261120T205207Z}" --raw-root "${IXI_RAW_ROOT:-/data/mooncake/P/IXI_raw}"
          --external-manifest "${LPBA_MANIFEST:-/data/mooncake/P/LPBA40_prepared/manifest.json}"
          --oasis-root "${OASIS_ALL_ROOT:-/data/mooncake/P/OASIS_L2R_2021_task03/All}")
    phase() {
        local stage=$1 filter=${2:-all} slot i gpu seed arm ds count=8 failed=0 pids=()
        [[ "$stage" != fit ]] || count=4
        for ((slot=0;slot<n && slot<count;slot++)); do
            (
                local lane_failed=0
                for ((i=slot;i<count;i+=n)); do
                    gpu=${GPU[$slot]}
                    if [[ "$stage" = fit || "$stage" = evaluate ]]; then
                        seed=$((i%2))
                        arm=half
                        if (( (i/2)%2 )); then arm=synthetic; fi
                        [[ "$filter" = all || "$filter" = "$arm" ]] || continue
                        if [[ "$stage" = fit ]]; then
                            job "fit_${arm}_s$seed" "$gpu" "${cmd[@]}" fit "${opts[@]}" --arm "$arm" --seed "$seed" --exp "${RUN_ID}_${arm}_s$seed" || lane_failed=1
                        else
                            if [[ $(cat "$RUN/exit_codes/fit_${arm}_s$seed.txt" 2>/dev/null) != 0 ]]; then
                                log "SKIP scores for ${arm}_s$seed (fit incomplete)"
                                lane_failed=1
                                continue
                            fi
                            for ds in IXI LPBA OASIS; do
                                job "score_${ds}_${arm}_s${seed}_$((i/4))" "$gpu" "${cmd[@]}" evaluate "${opts[@]}" --dataset "$ds" --arm "$arm" --seed "$seed" --lane "$((i/4))" --lanes 2 || lane_failed=1
                            done
                        fi
                    else
                        if [[ "$stage" = predict_volumes ]]; then gpu=""; fi
                        job "${stage}_$i" "$gpu" "${cmd[@]}" "$stage" "${opts[@]}" --lane "$i" --lanes 8 || lane_failed=1
                    fi
                done
                exit "$lane_failed"
            ) & pids+=($!)
        done
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        return "$failed"
    }
    job prepare "" "${cmd[@]}" prepare "${opts[@]}"
    if job predictors "" "${cmd[@]}" predictors "${opts[@]}" &&
       phase predict_volumes &&
       job manifest_ready "" "${cmd[@]}" manifest_ready "${opts[@]}" &&
       phase gradients; then
        failed=0
        phase fit || failed=1
        phase evaluate || failed=1
        phase spatial || failed=1
        [ "$failed" = 0 ] || exit 1
    else
        log "Synthetic preparation or gradient check failed; running the independent measured half-dose control"
        phase fit half || true
        phase evaluate half || true
        exit 1
    fi
    job summary "" "${cmd[@]}" summary "${opts[@]}"
    log "FINISHED exit=0"
    exit 0
fi
if [[ "$WORKFLOW" = syn ]]; then
    opts=(--out "$RUN" --manifest "$MANIFEST" --source "${SOURCE_RUN:?Set BF source directory}" --raw-root "${IXI_RAW_ROOT:-/data/mooncake/P/IXI_raw}")
    cmd=("$PY" -m experiments.contrast_syn_pilot)
    syn_phase() {
        local split=$1 variant=$2 lanes=$3 slot lane pid failed=0 pids=()
        for ((slot=0;slot<n && slot<lanes;slot++)); do
            (
                for ((lane=slot;lane<lanes;lane+=n)); do
                    job "${split}_${variant}_$lane" "${GPU[$slot]}" "${cmd[@]}" evaluate "${opts[@]}" \
                        --split "$split" --variant "$variant" --lane "$lane" --lanes "$lanes" || exit 1
                done
            ) & pids+=($!)
        done
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        return "$failed"
    }
    job prepare "" "${cmd[@]}" prepare "${opts[@]}"
    job smoke "${GPU[0]}" "${cmd[@]}" evaluate "${opts[@]}" --smoke
    syn_phase discovery main 8
    syn_phase discovery long 4
    syn_phase discovery shift 4
    job discovery_decision "" "${cmd[@]}" decision "${opts[@]}"
    if [[ $(cat "$RUN/discovery.continue") = yes ]]; then
        job synth_fit "" "${cmd[@]}" synth_fit "${opts[@]}"
        syn_phase discovery synthetic 8
        syn_phase selection main 8
        syn_phase selection synthetic 8
        job selection_decision "" "${cmd[@]}" decision "${opts[@]}" --split selection
        if [[ $(cat "$RUN/selection.continue") = yes ]]; then syn_phase bank main 8; fi
    fi
    job summary "" "${cmd[@]}" summary "${opts[@]}"
    log "FINISHED exit=0"
    exit 0
fi
cmd=("$PY" -m experiments.contrast_t2_pilot)
opts=(--out "$RUN" --manifest "$MANIFEST" --checkpoint "$PARENT" --source "${SOURCE_RUN:?Set BF source directory}")
arms=(selective global shuffled)
read -r -a previews <<< "${T2_PREVIEW_PAIRS:-}"
bind manifest "$MANIFEST"
job prepare "" "${cmd[@]}" prepare "${opts[@]}" --preview-pairs "${previews[@]}"
pids=() failed=0
job calibrate "${GPU[0]}" "${cmd[@]}" calibrate "${opts[@]}" & pids+=($!)
for ((slot=1;slot<n;slot++)); do
    (
        for ((i=slot-1;i<16;i+=n-1)); do
            seed=$((i / 8)) lane=$((i % 8))
            job "diagnose_${seed}_$lane" "${GPU[$slot]}" "${cmd[@]}" diagnose "${opts[@]}" --seed "$seed" --lane "$lane" --lanes 8
        done
    ) & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || exit 1
job premise "" "${cmd[@]}" premise "${opts[@]}"
run_training="$(cat "$RUN/run_training.txt")"
if [ "$run_training" = yes ]; then
    for seed in 0 1; do
        if [ "$seed" = 1 ]; then
            run_seed1="$(cat "$RUN/run_seed1.txt")"
            if [ "$run_seed1" = no ]; then log "SKIP seed1 (pilot criterion)"; break; fi
            [ "$run_seed1" = yes ] || exit 1
        fi
        pids=()
        for i in "${!arms[@]}"; do
            arm=${arms[$i]}
            job "fit_${arm}_s$seed" "${GPU[$i]}" "${cmd[@]}" fit "${opts[@]}" --seed "$seed" --arm "$arm" --exp "${RUN_ID}_${arm}_s$seed" & pids+=($!)
        done
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        [ "$failed" = 0 ] || break
        pids=()
        for ((slot=0;slot<n;slot++)); do
            (
                for ((i=slot;i<24;i+=n)); do
                    arm=${arms[$((i % 3))]} lane=$((i / 3))
                    job "score_${arm}_${seed}_$lane" "${GPU[$slot]}" "${cmd[@]}" evaluate "${opts[@]}" --seed "$seed" --arm "$arm" --lane "$lane" --lanes 8
                done
            ) & pids+=($!)
        done
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        if [ "$failed" != 0 ] || ! job "decision_s$seed" "" "${cmd[@]}" decision "${opts[@]}" --seed "$seed"; then failed=1; break; fi
    done
elif [ "$run_training" = no ]; then log "SKIP training (premise criterion)"
else exit 1; fi
if [ "$failed" = 0 ]; then job summary "" "${cmd[@]}" summary "${opts[@]}" || failed=1; fi
log "FINISHED exit=$failed"
exit "$failed"
