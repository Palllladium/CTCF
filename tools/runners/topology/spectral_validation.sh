#!/usr/bin/env bash
# Forward explicit --test or --val MODEL, --gpus LIST, --cpu N|max and --store DIR.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec "${PYBIN:-python}" -Bu -m experiments.certificate.spectral_validation "$@"
