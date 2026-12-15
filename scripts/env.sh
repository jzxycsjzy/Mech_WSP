#!/usr/bin/env bash
# Source this file from any directory. It does not read or set credentials.
if [[ -z "${BASH_VERSION:-}" ]]; then
  printf '%s\n' 'scripts/env.sh requires bash.' >&2
  return 1 2>/dev/null || exit 1
fi
_MECH_WSP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MECH_WSP_ROOT="$_MECH_WSP_ROOT"
export MECH_WSP_MAIN_PYTHON="$MECH_WSP_ROOT/.venv/bin/python"
export MECH_WSP_VLLM_PYTHON="$MECH_WSP_ROOT/.venv-infer/bin/python"
export LRP_NUMERIC_PYTHON="$MECH_WSP_ROOT/.venv-cpu/bin/python"
export LRP_NUMERIC_SANDBOX="${LRP_NUMERIC_SANDBOX:-landlock}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$MECH_WSP_ROOT/src:$MECH_WSP_ROOT:$MECH_WSP_ROOT/external/AutoSaddler/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$MECH_WSP_ROOT/.venv/bin:$PATH"
export TMPDIR="$MECH_WSP_ROOT/temp/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PIP_CACHE_DIR="$MECH_WSP_ROOT/temp/pip"
export UV_CACHE_DIR="$MECH_WSP_ROOT/temp/uv"
export XDG_CACHE_HOME="$MECH_WSP_ROOT/temp/xdg"
export HF_HOME="$MECH_WSP_ROOT/temp/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$MECH_WSP_ROOT/temp/torch"
export VLLM_CACHE_ROOT="$MECH_WSP_ROOT/temp/vllm"
export VLLM_CONFIG_ROOT="$MECH_WSP_ROOT/runtime/vllm_config"
export TRITON_CACHE_DIR="$MECH_WSP_ROOT/temp/triton"
export TORCHINDUCTOR_CACHE_DIR="$MECH_WSP_ROOT/temp/inductor"
export CUDA_CACHE_PATH="$MECH_WSP_ROOT/temp/cuda"
export NUMBA_CACHE_DIR="$MECH_WSP_ROOT/temp/numba"
export MPLCONFIGDIR="$MECH_WSP_ROOT/temp/matplotlib"
export NLTK_DATA="$MECH_WSP_ROOT/temp/assets/nltk"
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
mkdir -p -- "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" \
  "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$VLLM_CACHE_ROOT" \
  "$VLLM_CONFIG_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
  "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$NLTK_DATA"
unset _MECH_WSP_ROOT
