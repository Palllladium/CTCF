#!/usr/bin/env bash
# Paired IXI contrasts, frozen consensus and follow-up diagnostics.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MODE="${1:-start}"
RUN_ID="${2:-B_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid RUN_ID"; exit 1; }
RUN="${CONTRASTS_ROOT:-results/contrasts}/$RUN_ID"
WORKFLOW="${WORKFLOW:-$(cat "$RUN/workflow.txt" 2>/dev/null || echo main)}"
[[ "$WORKFLOW" = main || "$WORKFLOW" = followup || "$WORKFLOW" = mechanism || "$WORKFLOW" = factorial || "$WORKFLOW" = boundary || "$WORKFLOW" = selective_t2 ]] || { echo "Unknown WORKFLOW"; exit 1; }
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
DATA="${OASIS_ALL_ROOT:-/data/mooncake/P/OASIS_L2R_2021_task03/All}"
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
PIDS=()
REQUIRED=(pretests check parent b0 b1 b2 summary consensus)
if [ "$WORKFLOW" = followup ]; then REQUIRED=(pretests prepare profile controls anchor repair smooth summary repair_summary); fi
if [ "$WORKFLOW" = mechanism ]; then REQUIRED=(pretests prepare controls weights t2 smooth summary lumir_check lumir_profile lumir_train lumir_cert lumir_contrasts); fi
if [ "$WORKFLOW" = factorial ]; then REQUIRED=(pretests prepare profile training evaluation summary); fi
if [ "$WORKFLOW" = boundary ]; then REQUIRED=(pretests prepare anchor decision summary); fi
if [ "$WORKFLOW" = selective_t2 ]; then REQUIRED=(pretests prepare calibrate premise summary); fi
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
[ "${#GPU[@]}" -gt 0 ] && { [ "$WORKFLOW" = boundary ] || [ -f "$PARENT" ]; } || { echo "Missing GPU or parent checkpoint"; exit 1; }
[[ "$WORKFLOW" = boundary || "$WORKFLOW" = selective_t2 || -d "$DATA" ]] || { echo "Missing OASIS data"; exit 1; }
[ "$WORKFLOW" = boundary ] || bind parent "$PARENT"
FREE_DEFAULT=200
if [ "$WORKFLOW" = followup ]; then FREE_DEFAULT=80; fi
if [ "$WORKFLOW" = mechanism ]; then FREE_DEFAULT=100; fi
if [ "$WORKFLOW" = factorial ]; then FREE_DEFAULT=300; fi
if [ "$WORKFLOW" = selective_t2 ]; then FREE_DEFAULT=20; fi
"$PY" -c 'import shutil,sys; from pathlib import Path; root=Path(sys.argv[2]); used=sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink()) if sys.argv[3] in ("factorial","boundary") else 0; sys.exit(shutil.disk_usage(root).free + used < int(sys.argv[1])*1024**3)' "${MIN_FREE_GIB:-$FREE_DEFAULT}" "$RUN" "$WORKFLOW"

job() {
    local task=$1 gpu=$2 code=0; shift 2
    if [[ "$task" != prepare && "$task" != preflight && "$task" != summary ]] && [ "$(cat "$RUN/exit_codes/$task.txt" 2>/dev/null || true)" = 0 ]; then log "SKIP $task (completed)"; return 0; fi
    log "START $task GPU=$gpu LOG=$LOGS/$task.log"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$@" > "$LOGS/$task.log" 2>&1 || code=$?
    echo "$code" > "$RUN/exit_codes/$task.txt"
    if [ "$code" = 0 ]; then log "PASS $task"; else log "ERROR $task (exit $code)"; fi
    return "$code"
}
if [ "${PRETESTS:-1}" = 1 ]; then
    TESTS=(tools/analysis/tests/test_contrasts.py tools/analysis/tests/test_contrasts_runner.py tools/analysis/tests/test_precision.py)
    if [ "$WORKFLOW" = followup ]; then TESTS+=(tools/analysis/tests/test_contrast_checks.py tools/analysis/tests/test_repair_checks.py); fi
    if [ "$WORKFLOW" = mechanism ]; then TESTS+=(tools/analysis/tests/test_contrast_checks.py tools/analysis/tests/test_contrast_probes.py tools/analysis/tests/test_representation.py tools/analysis/tests/test_lumir_probes.py tools/analysis/tests/test_lumir.py tools/analysis/tests/test_distributed.py); fi
    if [ "$WORKFLOW" = factorial ]; then TESTS=(tools/analysis/tests/test_contrast_factorial.py tools/analysis/tests/test_contrast_supervision.py tools/analysis/tests/test_factorial_runner.py tools/analysis/tests/test_contrast_readout.py); fi
    if [ "$WORKFLOW" = boundary ]; then TESTS=(tools/analysis/tests/test_contrast_boundary.py); fi
    if [ "$WORKFLOW" = selective_t2 ]; then TESTS=(tools/analysis/tests/test_contrast_t2_pilot.py); fi
    job pretests "" "$PY" -m pytest -q "${TESTS[@]}" \
        tools/analysis/tests/test_run_artifacts.py::RunArtifactsTest::test_failed_run_can_be_packaged_without_site_packages
else echo 0 > "$RUN/exit_codes/pretests.txt"; log "SKIPPED pretests: PRETESTS=0"; fi
if [ "$WORKFLOW" = selective_t2 ]; then
    n=${#GPU[@]}
    [[ "$n" = 4 || "$n" = 8 ]] || { log "Selective T2 requires 4 or 8 GPUs"; exit 1; }
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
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
fi
if [ "$WORKFLOW" = boundary ]; then
    n=${#GPU[@]}
    [[ "$n" = 4 || "$n" = 8 ]] || exit 1
    cmd=("$PY" -m experiments.contrast_boundary_eval)
    opts=(--out "$RUN" --manifest "$MANIFEST" --source "${SOURCE_RUN:?Set BF source directory}")
    bind manifest "$MANIFEST"
    job prepare "" "${cmd[@]}" prepare "${opts[@]}"
    job anchor "${GPU[0]}" "${cmd[@]}" anchor "${opts[@]}"
    for split in discovery selection sealed IXI; do
        if [ "$split" = sealed ]; then job decision "" "${cmd[@]}" decision "${opts[@]}"; fi
        if [[ "$split" = sealed || "$split" = IXI ]] && [ -f "$RUN/followup.txt" ] && ! grep -q "[[:alnum:]]" "$RUN/followup.txt"; then log "SKIP $split (selection criterion)"; continue; fi
        pids=()
        for ((slot=0;slot<n;slot++)); do
            (
                for ((i=slot;i<16;i+=n)); do
                    seed=$((i/8))
                    lane=$((i%8))
                    job "${split}_${seed}_${lane}" "${GPU[slot]}" "${cmd[@]}" evaluate "${opts[@]}" --split "$split" --seed "$seed" --lane "$lane" --lanes 8 || exit 1
                done
            ) &
            pids+=($!)
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        [ "$failed" = 0 ] || exit 1
    done
    job summary "" "${cmd[@]}" summary "${opts[@]}"
    log "FINISHED exit=0"
    exit 0
fi
factorial() {
    local n=${#GPU[@]} failed=0 fit_code=0 eval_code=0 slot i name split seed arm lane chunks pid
    local source="${SOURCE_RUN:-results/contrasts/BW_20261120T205207Z}"
    local -a common=(--out "$RUN" --manifest "$MANIFEST" --external_manifest "${LPBA_MANIFEST:-/data/mooncake/P/LPBA40_prepared/manifest.json}" --source "$source" --checkpoint "$PARENT" --oasis_root "$DATA")
    local -a fit=("$PY" -m experiments.contrast_supervision) study=("$PY" -m experiments.contrast_factorial)
    local -a train_common=(--out "$RUN" --manifest "$MANIFEST" --checkpoint "$PARENT")
    local -a arms=(b0_s0 b0_s1 b1_s1) pids=() tasks=()
    [[ $n = 4 || $n = 8 ]] || { log "Factorial dispatch requires 4 or 8 GPUs"; return 1; }
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    job prepare "" "${study[@]}" prepare "${common[@]}" || return 1
    job profile "${GPU[0]}" "${fit[@]}" profile "${train_common[@]}" --arm b0 --seed 1 --exp "${RUN_ID}_profile" || return 1
    for i in "${!arms[@]}"; do
        name=${arms[$i]}
        job "fit_$name" "${GPU[$i]}" "${fit[@]}" train "${train_common[@]}" --arm "${name%_s*}" --seed "${name##*_s}" --exp "${RUN_ID}_$name" &
        pids+=($!)
    done
    for seed in 0 1; do tasks+=("spatial discovery $seed 0 1"); done
    for name in su_010 su_101; do
        if [ "$n" = 8 ]; then
            for split in LPBA OASIS; do tasks+=("endpoint $split $name 0 1"); done
        fi
    done
    factorial_queue() {
        local start=$1 count=$2 j stage split variant lane chunks code=0 status=0
        local -a workers=() options=()
        for ((slot=0; slot<count; slot++)); do
            (
                for ((j=slot; j<${#tasks[@]}; j+=count)); do
                    read -r stage split variant lane chunks <<< "${tasks[$j]}"
                    if [ "$stage" = spatial ]; then
                        options=(--seed "$variant")
                    else
                        options=(--model "$variant")
                    fi
                    job "${stage}_${split}_${variant}_${lane}" "${GPU[$((start+slot))]}" "${study[@]}" "$stage" "${common[@]}" \
                        --split "$split" "${options[@]}" --lane "$lane" --lanes "$chunks" || code=1
                done
                exit "$code"
            ) & workers+=($!)
        done
        for pid in "${workers[@]}"; do wait "$pid" || status=1; done
        return "$status"
    }
    factorial_queue 3 "$((n-3))" & local early=$!
    for pid in "${pids[@]}"; do wait "$pid" || fit_code=1; done
    echo "$fit_code" > "$RUN/exit_codes/training.txt"
    wait "$early" || true
    for seed in 0 1; do
        [ "$(cat "$RUN/exit_codes/spatial_discovery_${seed}_0.txt")" = 0 ] || eval_code=1
    done
    tasks=()
    for ((lane=0; lane<8; lane++)); do
        for seed in 0 1; do
            if [ "$(cat "$RUN/exit_codes/spatial_discovery_${seed}_0.txt")" = 0 ]; then
                tasks+=("spatial selection $seed $lane 8")
            fi
        done
    done
    # Equal-sized shard groups distribute each costly model/cohort over all four or eight devices.
    for name in dice_b0_s0 dice_b0_s1 dice_b1_s1 su_010 su_101; do
        if [[ "$name" = dice_* ]] && [ "$(cat "$RUN/exit_codes/fit_${name#dice_}.txt")" != 0 ]; then continue; fi
        for split in sealed IXI LPBA OASIS; do
            chunks=1; [[ "$split" != IXI && "$split" != sealed ]] || chunks=8
            for ((lane=0; lane<chunks; lane++)); do tasks+=("endpoint $split $name $lane $chunks"); done
        done
    done
    factorial_queue 0 "$n" || eval_code=1
    echo "$eval_code" > "$RUN/exit_codes/evaluation.txt"
    job summary "" "${study[@]}" summary "${common[@]}" || failed=1
    [ "$fit_code" = 0 ] && [ "$eval_code" = 0 ] && [ "$failed" = 0 ]
}
if [ "$WORKFLOW" = factorial ]; then
    failed=0
    factorial || failed=1
    log "FINISHED exit=$failed"
    exit "$failed"
fi
mechanism() {
    local source="${SOURCE_RUN:-results/contrasts/B_CHECK_20261110T211549Z}" original="${ORIGINAL_RUN:-results/contrasts/B_20261108T180120Z}"
    local -a common=(--source "$source" --original "$original" --manifest "$MANIFEST" --checkpoint "$PARENT" --out "$RUN")
    local status=0 pid lumir_pid="" slot
    [ "${#GPU[@]}" = 4 ] || [ "${#GPU[@]}" = 8 ] || { echo "Mechanism dispatch requires 4 or 8 GPUs"; return 1; }
    bind manifest "$MANIFEST" || return 1
    job prepare "" "$PY" -m experiments.contrast_probes prepare "${common[@]}" || return 1
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}" CTCF_DATA_DIR="${CTCF_DATA_DIR:-/data/mooncake/P}"
    lumir_lane() {
        local devices=$1 first=$2 code=0 resume=0 exp="${RUN_ID}_mind" raw
        raw="${LUMIR_RAW_CHECKPOINT:-results/CALIBRATION_20261029T035516Z_78301dd6d80c_lumir_control/ckpt/last.pth}"
        [ -f "$raw" ] || { log "HELD LUMIR: raw reference checkpoint missing"; return 1; }
        local -a options=(PYBIN="$PY" GPUS="$devices" GLOBAL_BATCH=4 BATCH_SIZE=1 PRECISION=bf16 CONFIG=CTCF-CascadeA-Mamba
            MODEL="--l3_svf 0 --input_representation mind6" TRAIN="--lr 0.0001 --seed 0" TIME_STEPS=6 PAIRS=lumir25 PRETESTS=0)
        job lumir_check "$first" "$PY" -m experiments.lumir_probes check --out "$RUN/lumir_check_$ATTEMPT" || return 1
        job lumir_profile "$first" env "${options[@]}" PROFILE=1 RESUME=0 PROFILE_UPDATES=20 PERF_WARMUP_UPDATES=5 \
            PROFILE_EXP="${RUN_ID}_mind_profile_$ATTEMPT" bash tools/runners/train/lumir.sh || return 1
        [ ! -f "$RUN/lumir_exp.txt" ] || exp="$(cat "$RUN/lumir_exp.txt")"
        if [ -f "results/$exp/ckpt/last.pth" ]; then resume=1
        elif [ -d "results/lumir/$exp" ]; then exp="${RUN_ID}_mind_$ATTEMPT"; fi
        echo "$exp" > "$RUN/lumir_exp.txt"
        job lumir_train "$first" env "${options[@]}" EXP="$exp" PROFILE=0 RESUME="$resume" STAGES=ramp EPOCHS=40 ITERS=1000 \
            bash tools/runners/train/lumir.sh || return 1
        job lumir_cert "$first" "$PY" -m experiments.export_lumir --ds LUMIR --paths 3 --config CTCF-CascadeA-Mamba \
            --l3_svf 0 --input_representation mind6 --time_steps 6 --precision bf16 --pairs lumir25 --certified 1 \
            --ckpt "results/$exp/ckpt/last.pth" --out "results/lumir/$exp/certified_lumir25" --name "${exp}_certified" || code=1
        job lumir_contrasts "$first" "$PY" -m experiments.lumir_probes contrasts --checkpoint "results/$exp/ckpt/last.pth" \
            --raw-checkpoint "$raw" --out "$RUN/lumir_contrasts" || code=1
        return "$code"
    }
    if [ "${#GPU[@]}" = 8 ]; then lumir_lane "${GPU[*]:4:4}" "${GPU[4]}" & lumir_pid=$!; fi
    PIDS=()
    for slot in 0 1 2 3; do
        (
            names=(half_t1 full_t1_t2 b0_s1 b1_s1); arms=(b1 b1 b0 b1); seeds=(0 0 1 1); epochs=(3 3 10 10)
            a=(0.5 1 1 0.5); b=(0 0.5 0 0.5); name=${names[$slot]}; code=0
            if job "$name" "${GPU[$slot]}" "$PY" -m experiments.contrast_diagnostics train --source "$source" --manifest "$MANIFEST" \
                --checkpoint "$PARENT" --out "$RUN/$name" --exp "${RUN_ID}_$name" --arm "${arms[$slot]}" --w_reg 1 \
                --seed "${seeds[$slot]}" --epochs "${epochs[$slot]}" --t1_weight "${a[$slot]}" --t2_weight "${b[$slot]}"; then
                readouts=(3); [ "${epochs[$slot]}" = 3 ] || readouts+=(10)
                for epoch in "${readouts[@]}"; do
                    job "cert_${name}_$epoch" "${GPU[$slot]}" "$PY" -m experiments.repair_diagnostics short \
                        --source "$original" --out "$RUN" --manifest "$MANIFEST" --arm-dir "$RUN/$name" --epoch "$epoch" || code=1
                done
            else code=1; fi
            exit "$code"
        ) & PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || status=1; done
    echo "$status" > "$RUN/exit_codes/controls.txt"
    PIDS=()
    for slot in 0 1 2; do
        (
            tasks=(weights t2 smooth)
            job "${tasks[$slot]}" "${GPU[$slot]}" "$PY" -m experiments.contrast_probes "${tasks[$slot]}" "${common[@]}"
        ) & PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || status=1; done
    job summary "" "$PY" -m experiments.contrast_probes summary "${common[@]}" || status=1
    if [ -n "$lumir_pid" ]; then wait "$lumir_pid" || status=1
    else lumir_lane "${GPU[*]}" "${GPU[0]}" || status=1; fi
    return "$status"
}
if [ "$WORKFLOW" = mechanism ]; then
    failed=0
    mechanism || failed=1
    log "FINISHED exit=$failed"
    exit "$failed"
fi
followup() {
    local source="${SOURCE_RUN:-results/contrasts/B_20261108T180120Z}" status=0 repair_pid slots slot name gpu repeat workers benchmark controls first pid
    local -a common=(--source "$source" --manifest "$MANIFEST" --checkpoint "$PARENT")
    local -a repair=(--source "$source" --manifest "$MANIFEST" --out "$RUN" --oasis-root "$DATA")
    [ -f "$MANIFEST" ] && [ -f "$source/head.txt" ] || { echo "Missing source run or manifest"; return 1; }
    bind manifest "$MANIFEST" || return 1
    bind source "$source/parent/recipe.json" || return 1
    job prepare "" "$PY" -m experiments.contrast_diagnostics prepare "${common[@]}" --out "$RUN" || return 1
    for workers in 0 8; do
        for benchmark in 0 1; do
            name="profile_${workers}_${benchmark}"
            job "$name" "${GPU[0]}" "$PY" -m experiments.contrast_diagnostics profile "${common[@]}" \
                --out "$RUN/$name" --exp "${RUN_ID}_${name}_$ATTEMPT" --workers "$workers" --benchmark "$benchmark" || status=1
        done
    done
    echo "$status" > "$RUN/exit_codes/profile.txt"
    short_control() {
        local name=$1 gpu=$2 arm=$3 reg=$4 seed=${5:-0}
        job "$name" "$gpu" "$PY" -m experiments.contrast_diagnostics train "${common[@]}" \
            --out "$RUN/$name" --exp "${RUN_ID}_$name" --arm "$arm" --w_reg "$reg" --seed "$seed" || return 1
        job "cert_$name" "$gpu" "$PY" -m experiments.repair_diagnostics short "${repair[@]}" --arm-dir "$RUN/$name"
    }
    if [ "${#GPU[@]}" -gt 1 ]; then
        job repair "${GPU[-1]}" "$PY" -m experiments.repair_diagnostics saved "${repair[@]}" & repair_pid=$!
        slots=$((${#GPU[@]}-1))
    else
        job repair "${GPU[0]}" "$PY" -m experiments.repair_diagnostics saved "${repair[@]}" || status=1
        slots=1; repair_pid=""
    fi
    PIDS=()
    for ((slot=0; slot<slots; slot++)); do
        (
            code=0; names=(b0_w4_s0 b0_w1_s0 b1_w1_s0 b2_w1_s0)
            for ((index=slot; index<4; index+=slots)); do
                name=${names[$index]}; arm=${name%%_*}; reg=${name:4:1}
                short_control "$name" "${GPU[$slot]}" "$arm" "$reg" || code=1
            done
            exit "$code"
        ) & PIDS+=($!)
    done
    controls=0
    for pid in "${PIDS[@]}"; do wait "$pid" || controls=1; done
    echo "$controls" > "$RUN/exit_codes/controls.txt"
    [ "$controls" = 0 ] || status=1
    job anchor "" "$PY" -m experiments.contrast_diagnostics anchor "${common[@]}" --out "$RUN" --exp "${RUN_ID}_b0_w4_s0" || status=1
    if [ -f "$RUN/anchor.json" ] && "$PY" -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["add_b1_w4"])' "$RUN/anchor.json"; then
        short_control b1_w4_s0 "${GPU[0]}" b1 4 || status=1
    fi
    job decision "" "$PY" -m experiments.contrast_diagnostics decide "${common[@]}" --out "$RUN" || status=1
    if [ -f "$RUN/decision.json" ]; then
        repeat=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["repeat_arm"] or "")' "$RUN/decision.json")
        if [ -n "$repeat" ]; then
            short_control b0_w1_s1 "${GPU[0]}" b0 1 1 & first=$!
            if [ "$slots" -gt 1 ]; then gpu=${GPU[1]}; else wait "$first" || status=1; first=""; gpu=${GPU[0]}; fi
            short_control "${repeat}_w1_s1" "$gpu" "$repeat" 1 1 || status=1
            if [ -n "$first" ]; then wait "$first" || status=1; fi
        fi
    fi
    job smooth "${GPU[0]}" "$PY" -m experiments.contrast_diagnostics smooth "${common[@]}" --out "$RUN/smoothing" || status=1
    job summary "" "$PY" -m experiments.contrast_diagnostics summary "${common[@]}" --out "$RUN" || status=1
    if [ -n "$repair_pid" ]; then wait "$repair_pid" || status=1; fi
    job repair_summary "" "$PY" -m experiments.repair_diagnostics finish "${repair[@]}" || status=1
    return "$status"
}
if [ "$WORKFLOW" = followup ]; then
    failed=0
    followup || failed=1
    log "FINISHED exit=$failed"
    exit "$failed"
fi
consensus() {
    job consensus "$1" "$PY" -m experiments.dispatch1.eval_consensus --checkpoint "$PARENT" --data "$DATA" --out "$RUN/consensus"
}
failed=0
CONSENSUS_PID=""
if [ "${#GPU[@]}" -gt 1 ]; then
    consensus "${GPU[-1]}" & CONSENSUS_PID=$!
    slots=$((${#GPU[@]}-1))
else
    consensus "${GPU[0]}" || failed=1
    slots=1
fi
arm() {
    local name=$1 exp="${RUN_ID}_$1" weights="results/${RUN_ID}_$1/ckpt/last.pth" resume=()
    [ ! -f "$weights" ] || resume=(--resume "$weights")
    "$PY" -m experiments.contrasts train --exp "$exp" --manifest "$MANIFEST" --arm "$name" \
        --checkpoint "$PARENT" --out "$RUN/$name" "${resume[@]}" &&
    "$PY" -m experiments.contrasts evaluate --manifest "$MANIFEST" --checkpoint "$weights" --arm "$name" --out "$RUN/$name"
}
if [ "${RUN_B:-1}" = 1 ] && [ -f "$MANIFEST" ]; then
    bind manifest "$MANIFEST"
    if job check "${GPU[0]}" "$PY" -m experiments.contrasts check --manifest "$MANIFEST" --checkpoint "$PARENT" --out "$RUN/check" \
        --consensus_reserve_hours "${CONSENSUS_HOURS:-8}"; then
        for ((slot=0; slot<slots; slot++)); do
            (
                status=0
                names=(b0 b1 b2)
                for ((index=slot; index<3; index+=slots)); do job "${names[$index]}" "${GPU[$slot]}" arm "${names[$index]}" || status=1; done
                exit "$status"
            ) & PIDS+=($!)
        done
    else failed=1; fi
else
    log "HELD B: supply IXI_MANIFEST after image review; consensus is independent"
    failed=1
fi
for pid in "${PIDS[@]}"; do wait "$pid" || failed=1; done
if [ "$(cat "$RUN/exit_codes/check.txt" 2>/dev/null || true)" = 0 ]; then
    job parent "${GPU[0]}" "$PY" -m experiments.contrasts evaluate --manifest "$MANIFEST" --checkpoint "$PARENT" --out "$RUN/parent" || failed=1
fi
job summary "" "$PY" -m experiments.contrasts summary --out "$RUN" || failed=1
if [ -n "$CONSENSUS_PID" ]; then wait "$CONSENSUS_PID" || failed=1; fi
log "FINISHED exit=$failed"
exit "$failed"
