#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash run_fused_deep_moe_jitter_test.sh {a3|a5}\n'
    printf 'Run the four-rank token jitter case with the same input sizes on A3 and A5.\n'
    printf 'Overrides: PYTHON_BIN (python3), HCCL_BUFFSIZE, CASE_TIMEOUT (15m).\n'
}

case "${1:-}" in
    a3)
        default_buffer=2000
        platform_args=(--moe-intermediate-size 4096)
        ;;
    a5)
        default_buffer=1024
        # A5 takes the post-SwiGLU width, so 2048 gives the same GMM1 width.
        platform_args=(--quant fp8_e4m3 --moe-intermediate-size 2048 --num-warmups 3 --num-tests 10)
        ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -ne 1 ]]; then
    usage >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-$default_buffer}
exec timeout --kill-after=30s "${CASE_TIMEOUT:-15m}" "${PYTHON_BIN:-python3}" -u \
    tests/python/deepep/test_fused_deep_moe.py \
    --num-processes 4 --num-tokens 32 --num-token-jitter 5 \
    --num-experts 64 --num-topk 8 --hidden 7168 "${platform_args[@]}"
