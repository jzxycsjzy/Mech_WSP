#!/usr/bin/env bash
set -euo pipefail
usage() {
  cat <<'HELP'
Usage: bash scripts/bootstrap.sh --cpu|--gpu|--check
  --cpu    Install the main CPU validation environment and CPU numerical worker;
           run dependency checks and the synthetic, credential-free smoke test.
  --gpu    Install the CUDA 12.8 main environment, separate vLLM environment,
           and CPU numerical worker; check versions without loading model weights.
  --check  Inspect existing local environments; no install, model or data download.
Requires Linux x86_64 and Python 3.12 with venv support.
MECH_WSP_PYTHON selects the Python 3.12 executable (default: python3.12).
MECH_WSP_TORCH_CPU_INDEX / MECH_WSP_TORCH_CUDA_INDEX may select an approved mirror.
HELP
}
case "${1:-}" in
  --cpu|--gpu|--check) mode="$1" ;;
  -h|--help|'') usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -eq 1 ]] || { usage >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
  printf '%s\n' 'This reference bootstrap targets Linux x86_64.' >&2; exit 1;
}
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd -- "$MECH_WSP_ROOT"
[[ -f pyproject.toml && -d src/lrp_editing ]] || {
  printf '%s\n' 'Run from a complete Mech_WSP source checkout.' >&2; exit 1;
}
python_bin="${MECH_WSP_PYTHON:-python3.12}"
cpu_index="${MECH_WSP_TORCH_CPU_INDEX:-https://download.pytorch.org/whl/cpu}"
cuda_index="${MECH_WSP_TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"
make_venv() {
  local directory="$1"
  "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12"'
  if [[ ! -x "$directory/bin/python" ]]; then "$python_bin" -m venv "$directory"; fi
  "$directory/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Existing venv is not Python 3.12"'
  "$directory/bin/python" -m pip install --upgrade pip
}
check_env() {
  local interpreter="$1" role="$2" expected_device="$3"
  [[ -x "$interpreter" ]] || { printf 'Missing environment: %s\n' "$interpreter" >&2; return 1; }
  "$interpreter" -m pip check
  "$interpreter" - "$role" "$expected_device" <<'PY'
import importlib.metadata as md
import json
import sys
import torch
role, device = sys.argv[1:]
assert sys.version_info[:2] == (3, 12), 'Expected Python 3.12'
expected = {
    'main': {'torch': '2.10.0', 'transformers': '4.57.6', 'numpy': '2.5.4',
             'github-copilot-sdk': '1.0.2'},
    'vllm': {'torch': '2.9.0', 'transformers': '4.57.3', 'vllm': '0.11.2', 'numpy': '2.2.6'},
    'numeric': {'torch': '2.15.0', 'numpy': '2.5.4'},
}[role]
versions = {name: md.version(name) for name in expected}
for name, wanted in expected.items():
    assert versions[name].split('+')[0] == wanted, (role, name, versions[name], wanted)
if device == 'cpu':
    assert torch.version.cuda is None and getattr(torch.version, 'hip', None) is None, 'CPU-only Torch required'
elif device == 'cuda':
    assert torch.version.cuda == '12.8', 'Reference GPU profile requires the CUDA 12.8 Torch build'
else:
    assert torch.version.cuda in (None, '12.8') and getattr(torch.version, 'hip', None) is None, 'Expected the reference CPU or CUDA 12.8 profile'
print(json.dumps({'role': role, 'python': sys.version.split()[0], 'packages': versions,
                  'torch_cuda_build': torch.version.cuda, 'gpu_execution_tested': False}, indent=2))
PY
}
if [[ "$mode" != --check ]]; then
  make_venv "$MECH_WSP_ROOT/.venv"
  if [[ "$mode" == --cpu ]]; then
    "$MECH_WSP_MAIN_PYTHON" -m pip install --index-url "$cpu_index" -r requirements/torch-main-cpu.txt
  else
    "$MECH_WSP_MAIN_PYTHON" -m pip install --index-url "$cuda_index" -r requirements/torch-main-cu128.txt
  fi
  "$MECH_WSP_MAIN_PYTHON" -m pip install -r requirements/main.txt -r requirements/dev.txt
  "$MECH_WSP_MAIN_PYTHON" -m pip install --no-deps -e '.[dev,evolution,copilot]'
  make_venv "$MECH_WSP_ROOT/.venv-cpu"
  "$LRP_NUMERIC_PYTHON" -m pip install --index-url "$cpu_index" -r requirements/torch-numeric-cpu.txt
  "$LRP_NUMERIC_PYTHON" -m pip install -r requirements/numeric.txt
  if [[ "$mode" == --gpu ]]; then
    make_venv "$MECH_WSP_ROOT/.venv-infer"
    "$MECH_WSP_VLLM_PYTHON" -m pip install --index-url "$cuda_index" -r requirements/torch-vllm-cu128.txt
    "$MECH_WSP_VLLM_PYTHON" -m pip install -r requirements/vllm.txt
  fi
fi
main_device=any
[[ "$mode" == --cpu ]] && main_device=cpu
[[ "$mode" == --gpu ]] && main_device=cuda
check_env "$MECH_WSP_MAIN_PYTHON" main "$main_device"
check_env "$LRP_NUMERIC_PYTHON" numeric cpu
if [[ "$mode" == --gpu || "$mode" == --check && -x "$MECH_WSP_VLLM_PYTHON" ]]; then
  check_env "$MECH_WSP_VLLM_PYTHON" vllm cuda
fi
if [[ "$mode" == --cpu ]]; then
  CUDA_VISIBLE_DEVICES='' "$MECH_WSP_MAIN_PYTHON" -m lrp_editing smoke \
    --output-root "$MECH_WSP_ROOT/runtime/bootstrap-smoke"
fi
printf '\nEnvironment check complete. Models, full datasets and Copilot login are separate.\n'
printf 'Use: source scripts/env.sh\n'
