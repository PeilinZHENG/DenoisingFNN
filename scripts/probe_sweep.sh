#!/usr/bin/env bash
set -eo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage="Usage: bash scripts/probe_sweep.sh [output_directory]"
case "${1:-}" in
  -h|--help) printf '%s\n' "$usage"; exit 0 ;;
esac
if (( $# > 1 )); then
  printf '%s\n' "$usage" >&2
  exit 2
fi

output_dir=${1:-"$script_dir/../probe_runs"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for scenario in independent gapped common narrower; do
  extra=()
  case "$scenario" in
    gapped) extra=(--readout-gap 2) ;;
    common) extra=(--device-common-readout-noise 0.03) ;;
    narrower) extra=(--eta 0.10) ;;
  esac
  "${DENOISINGFNN_PYTHON:-python}" -B "$script_dir/run.py" probe \
    --seed 20261213 --test-devices 128 --test-inputs 64 --frequencies 9 \
    --input-onsite-noise 0.01 "${extra[@]}" --output "$output_dir/$scenario.json"
done
