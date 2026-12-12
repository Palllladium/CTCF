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
  replay|panel|external) ;;
  *) echo "Usage: bash $0 {restore ARCHIVE_DIR|replay|panel|external|all}"; exit 2 ;;
esac
head=$(git rev-parse HEAD)
git diff --quiet HEAD -- || { echo 'Tracked changes in CTCF'; exit 2; }
module=experiments.repair_panel
expected=0; strict=--no-strict-checkpoint-load; steps=0
if [[ $phase == replay ]]; then
  module=experiments.repair_replay
  export PYTHONPATH="$PWD:$seq"
  [[ $(git -C "$seq" rev-parse HEAD) == ffef26513c88182caf3add70c4b5185bbc6dbb75 ]] || { echo 'Wrong SeqVP'; exit 2; }
  git -C "$seq" diff --quiet HEAD -- || { echo 'Tracked changes in SeqVP'; exit 2; }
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
{ printf 'PYBIN=%q IXI_ROOT=%q WEIGHTS=%q SEQVP=%q ' "$py" "$IXI_ROOT" "$WEIGHTS" "$seq"; printf 'bash %q %q\n' "$0" "$phase"; } > "$out/commands.sh"
git status --short --untracked-files=no > "$out/git_status.txt"
{ echo "BC_PAIRS=${BC_PAIRS:-default} OASIS_TEST=${OASIS_TEST:-default}"; if [[ $phase == replay ]]; then git -C "$seq" rev-parse HEAD; fi; nvidia-smi -L; "$py" -V; "$py" -m pip freeze; } > "$out/environment.txt"
"$py" - "$phase" <<'PY'
import sys, shutil, torch, surface_distance
if torch.cuda.device_count()!=8:sys.exit('Need eight visible GPUs')
if shutil.disk_usage('results').free < {'replay':6,'panel':16,'external':4}[sys.argv[1]]*1024**3:sys.exit('Insufficient disk space')
PY
args=("$out")
if [[ $phase == replay ]]; then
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
fi
pids=();rc=0;status=COMPLETE
for i in {0..7}; do
  CUDA_VISIBLE_DEVICES=$i "$py" -u -m "$module" "${args[@]}" "$i" > "$out/gpu$i.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if ((rc==0)); then "$py" -m "$module" "${args[@]}" summary || rc=1; fi
if ((rc)); then status=FAILED; fi
"$py" -m tools.analysis.run_artifacts finalize --run-root "$out" --run-id "$id" --status "$status" --exit-code "$rc" \
  --started-at "$start" --completed-at "$(date -u +%FT%TZ)" --git-head "$head" --branch "$(git branch --show-current)" \
  --gpu-index -1 --mode "ElCon_${phase}_8GPU" --paths-profile 3 --time-steps "$steps" --expected-preflights "$expected" "$strict" --remote-locator "${out}_fields"
"$py" -c 'import shutil,sys; print(shutil.make_archive(sys.argv[1],"zip","results",sys.argv[2]))' "$out" "$id"
sha256sum "$out.zip" | tee "$out.zip.sha256"
echo "$status $out.zip";exit "$rc"
