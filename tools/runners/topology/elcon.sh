#!/usr/bin/env bash
# Independent phases. Run from a clean Git checkout. Never mix checkpoint folders with run outputs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
py=${PYBIN:-python}
seq=${SEQVP:-../seq_vp_3d}
export IXI_ROOT=${IXI_ROOT:-../IXI_data} WEIGHTS=${WEIGHTS:-results/elcon_inputs}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase=${1:-help}
case "$phase" in
  restore) exec "$py" -m tools.analysis.certificate.restore_fields "${2:?Pass the directory containing the five archives}" "$WEIGHTS" ;;
  all)
    code=0
    for step in replay panel external; do bash "$0" "$step" || { echo "FAILED: $step"; code=1; }; done
    exit "$code" ;;
  next)
    code=0
    for step in official transfer; do bash "$0" "$step" || { echo "FAILED: $step"; code=1; }; done
    exit "$code" ;;
  final) phase=scaled ;;
  refine) test -f "${SCALED:?Set SCALED to the completed scaled directory}/run_manifest.json" ;;
  review|replay|panel|external|official|transfer|scaled) ;;
  *) echo "Usage: bash $0 {restore ARCHIVE_DIR|review|replay|panel|external|all|official|transfer|scaled|refine|final|next}"; exit 2 ;;
esac
devices=0,1,2,3,4,5,6,7
if [[ $phase == review || $phase == scaled || $phase == refine ]]; then devices=${GPUS:-$devices}; fi
[[ $devices =~ ^[0-9]+(,[0-9]+){0,7}$ ]] || { echo 'GPUS: expected 1-8 comma-separated indices'; exit 2; }
IFS=, read -ra ids <<< "$devices"
export ELCON_LANES=${#ids[@]}
head=$(git rev-parse HEAD)
git diff --quiet HEAD -- || { echo 'Tracked changes in CTCF'; exit 2; }
module=experiments.repair_panel
if [[ $phase == review ]]; then module=experiments.repair_review; fi
expected=0; strict=--no-strict-checkpoint-load; steps=0
extra=()
if [[ $phase == replay || $phase == transfer || $phase == scaled || $phase == refine ]]; then
  if [[ $phase == replay ]]; then module=experiments.repair_replay; fi
  export PYTHONPATH="$PWD:$seq"
  [[ $(git -C "$seq" rev-parse HEAD) == ffef26513c88182caf3add70c4b5185bbc6dbb75 ]] || { echo 'Wrong SeqVP'; exit 2; }
  git -C "$seq" diff --quiet HEAD -- || { echo 'Tracked changes in SeqVP'; exit 2; }
elif [[ $phase == official ]]; then
  expected=5; strict=--strict-checkpoint-load; extra+=(--allow-nondeterministic)
  export TM_ROOT=${TM_ROOT:-../ElCon_TransMorph} IXI_OFFICIAL=${IXI_OFFICIAL:-IXI_official}
  export CONVEX_ROOT=${CONVEX_ROOT:-../ElCon_ConvexAdam} EXTRA_PYTHONPATH=${EXTRA_PYTHONPATH:-../ElCon_deps}
  export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
  export PYTHONPATH="$PWD:$CONVEX_ROOT/src:$EXTRA_PYTHONPATH"
  tm_sha=6357a1d7fc44c36db9b1d1ccaa372409253142cf
  if [[ ! -e $TM_ROOT ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration.git "$TM_ROOT"
    git -C "$TM_ROOT" sparse-checkout set IXI/TransMorph IXI/Baseline_registration_methods/{CycleMorph,VoxelMorph-diff}
    git -C "$TM_ROOT" checkout --detach "$tm_sha"
  fi
  [[ $(git -C "$TM_ROOT" rev-parse HEAD) == "$tm_sha" ]] || { echo 'Wrong official IXI revision'; exit 2; }
  git -C "$TM_ROOT" diff --quiet HEAD -- || { echo 'Tracked changes in official IXI source'; exit 2; }
  if [[ ! -e $CONVEX_ROOT ]]; then
    git clone --no-checkout https://github.com/multimodallearning/convexAdam.git "$CONVEX_ROOT"
    git -C "$CONVEX_ROOT" checkout --detach b229e52e44b114e2040a503334c92269750c16b2
  fi
  if ! "$py" -c 'import future.utils' 2>/dev/null; then
    "$py" -m pip install --no-deps --target "$EXTRA_PYTHONPATH" future==1.0.0
  fi
  "$py" - <<'PY'
import ants, future.utils, timm, ml_collections
from tools.analysis.generate_external_fields import _convexadam_provenance
from convexAdam.convex_adam_MIND import convex_adam_pt
print(_convexadam_provenance())
PY
elif [[ $phase == panel ]]; then
  expected=8; strict=--strict-checkpoint-load; steps=6
  test -s models/CorrMLP/networks.py || { echo 'Restore ignored CorrMLP dependency from stage5-final'; exit 2; }
  for name in VXM LKU8 MAMBA VMAMBA CorrMLP DCA UTSR; do
    test -s "$WEIGHTS/$name.pth" || { echo "Missing $WEIGHTS/$name.pth"; exit 2; }
  done
  test -s results/CTCF_IXI_TUNED/ckpt/best.pth || { echo 'Missing CTCF checkpoint'; exit 2; }
fi
start=$(date -u +%FT%TZ); id=ElCon_${phase}_$(date -u +%Y%m%dT%H%M%SZ)_$$; out="$PWD/results/$id"
mkdir -p results; mkdir "$out"; echo "OUT=$out HEAD=$head"
{ if [[ $phase == official ]]; then printf 'TM_ROOT=%q IXI_OFFICIAL=%q CONVEX_ROOT=%q EXTRA_PYTHONPATH=%q ' "$TM_ROOT" "$IXI_OFFICIAL" "$CONVEX_ROOT" "$EXTRA_PYTHONPATH"; fi
  printf 'GPUS=%q SCALED=%q ' "$devices" "${SCALED:-}"; printf 'PYBIN=%q IXI_ROOT=%q WEIGHTS=%q SEQVP=%q ' "$py" "$IXI_ROOT" "$WEIGHTS" "$seq"; printf 'bash %q %q\n' "$0" "$phase"; } > "$out/commands.sh"
git status --short --untracked-files=no > "$out/git_status.txt"
{ echo "BC_PAIRS=${BC_PAIRS:-default} OASIS_TEST=${OASIS_TEST:-default}"; if [[ $phase == replay || $phase == transfer || $phase == scaled || $phase == refine ]]; then git -C "$seq" rev-parse HEAD; fi; if [[ $phase == official ]]; then git -C "$TM_ROOT" rev-parse HEAD; fi; nvidia-smi -L; "$py" -V; "$py" -m pip freeze; } > "$out/environment.txt"
CUDA_VISIBLE_DEVICES="$devices" "$py" - "$phase" "$ELCON_LANES" <<'PY'
import sys, shutil, torch, surface_distance
if torch.cuda.device_count()!=int(sys.argv[2]):sys.exit('Invalid or duplicate GPU indices')
if shutil.disk_usage('results').free < {'review':56,'replay':6,'panel':16,'external':4,'official':16,'transfer':18,'scaled':18,'refine':6}[sys.argv[1]]*1024**3:sys.exit('Insufficient disk space')
PY
args=("$out")
if [[ $phase == replay || $phase == transfer || $phase == scaled || $phase == refine ]]; then
  if [[ $phase != replay ]]; then args+=("$phase"); fi
  cp tools/analysis/manifests/repair_ixi.tsv "$out/datasets.tsv"
  "$py" - "$out" <<'PY'
import sys,csv
from experiments import repair_replay as m
from jd_curl.three_d.feasibility import certify_cell
for job in csv.DictReader(open(sys.argv[1]+'/datasets.tsv'),delimiter='\t'):
    for path in [m.BC/job['case']/(k+'.npz') for k in ('FF','REP')]+[m.VAL/(s+'.pkl') for s in job['case'].split('__')]:
        if not path.is_file():sys.exit('Missing '+str(path))
PY
else
  args+=("$phase")
  "$py" -m "$module" "${args[@]}" freeze
  if [[ $phase == official ]]; then
    cmp "$out/datasets.tsv" "${PANEL:-results/ElCon_panel_20261212T180758Z_330220}/datasets.tsv"
  fi
fi
pids=();rc=0;status=COMPLETE
for i in "${!ids[@]}"; do
  CUDA_VISIBLE_DEVICES=${ids[i]} "$py" -u -m "$module" "${args[@]}" "$i" > "$out/gpu${ids[i]}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if ((rc==0)); then "$py" -m "$module" "${args[@]}" summary || rc=1; fi
if ((rc)); then status=FAILED; fi
"$py" -m tools.analysis.run_artifacts finalize --run-root "$out" --run-id "$id" --status "$status" --exit-code "$rc" \
  --started-at "$start" --completed-at "$(date -u +%FT%TZ)" --git-head "$head" --branch "$(git branch --show-current)" \
  --gpu-index -1 --mode "ElCon_${phase}_${ELCON_LANES}GPU" --paths-profile 3 --time-steps "$steps" --expected-preflights "$expected" "$strict" "${extra[@]}" --remote-locator "${out}_fields"
"$py" -c 'import shutil,sys; print(shutil.make_archive(sys.argv[1],"zip","results",sys.argv[2]))' "$out" "$id"
sha256sum "$out.zip" | tee "$out.zip.sha256"
echo "$status $out.zip"
if [[ $1 == final && $rc == 0 ]]; then SCALED="$out" exec bash "$0" refine; fi
exit "$rc"
