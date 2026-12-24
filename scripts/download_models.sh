#!/usr/bin/env bash
# Download official Ora checkpoints from Hugging Face.

set -euo pipefail

PRECISION="nvfp4"
OUT_DIR="${ORA_MODEL_DIR:-./models}"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --precision nvfp4|fp8|mixed_nvfp4_fp8|all   Weight set to download (default: nvfp4)
  --out-dir DIR                               Target model directory (default: \$ORA_MODEL_DIR or ./models)
  --dry-run                                   Print download commands without executing
  -h, --help                                  Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --precision) PRECISION="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

download_repo() {
  local repo_id="$1"
  local local_sub="$2"
  local target="${OUT_DIR}/${local_sub}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] huggingface-cli download ${repo_id} --local-dir ${target}"
    return 0
  fi
  if command -v hf >/dev/null 2>&1; then
    hf download "${repo_id}" --local-dir "${target}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${repo_id}" --local-dir "${target}"
  else
    echo "Error: neither 'hf' nor 'huggingface-cli' found. Install via: pip install huggingface_hub" >&2
    exit 1
  fi
}

mkdir -p "${OUT_DIR}"

case "${PRECISION}" in
  nvfp4)
    download_repo "Amazon-FAR/Ora-NVFP4" "policy-nvfp4"
    download_repo "Amazon-FAR/Ora-DFlash2-NVFP4" "dflash2-nvfp4"
    ;;
  fp8)
    download_repo "Amazon-FAR/Ora-FP8" "policy-fp8"
    download_repo "Amazon-FAR/Ora-DFlash2-FP8" "dflash2-fp8"
    ;;
  mixed_nvfp4_fp8)
    download_repo "Amazon-FAR/Ora-NVFP4" "policy-nvfp4"
    download_repo "Amazon-FAR/Ora-FP8" "policy-fp8"
    download_repo "Amazon-FAR/Ora-DFlash2-FP8" "dflash2-fp8"
    ;;
  all)
    download_repo "Amazon-FAR/Ora-NVFP4" "policy-nvfp4"
    download_repo "Amazon-FAR/Ora-DFlash2-NVFP4" "dflash2-nvfp4"
    download_repo "Amazon-FAR/Ora-FP8" "policy-fp8"
    download_repo "Amazon-FAR/Ora-DFlash2-FP8" "dflash2-fp8"
    ;;
  *)
    echo "Unsupported precision: ${PRECISION}" >&2
    usage
    exit 2
    ;;
esac

echo "[ora-ora] Models ready under ${OUT_DIR}"
