#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run_fused_deep_moe_tests.sh {a3|a5}

Run FusedDeepMoe regression cases on four NPUs in one server.
Overrides: PYTHON_BIN (python3), HCCL_BUFFSIZE, CASE_TIMEOUT (15m per case).
EOF
}

case "${1:-}" in
    a3) default_buffer=2000 ;;
    a5) default_buffer=1024 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -ne 1 ]]; then
    usage >&2
    exit 2
fi
platform=$1

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin=${PYTHON_BIN:-python3}
case_timeout=${CASE_TIMEOUT:-15m}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-$default_buffer}
command -v "$python_bin" >/dev/null || { printf 'Python executable not found: %s\n' "$python_bin" >&2; exit 2; }
command -v timeout >/dev/null || { printf 'GNU timeout is required.\n' >&2; exit 2; }

fused_test=tests/python/deepep/test_fused_deep_moe.py
passed=0
failed_cases=()

run_case() {
    local name=$1 status
    shift
    printf '\n=== %s ===\n' "$name"
    if timeout --kill-after=30s "$case_timeout" "$python_bin" -u "$@"; then
        printf 'PASS: %s\n' "$name"
        passed=$((passed + 1))
    else
        status=$?
        printf 'FAIL: %s (exit %d)\n' "$name" "$status" >&2
        failed_cases+=("$name (exit $status)")
    fi
}

printf 'Platform: %s | ranks: 4 | HCCL_BUFFSIZE: %s | DEEPEP_HCCL_BUFFSIZE: %s\n' \
    "$platform" "$HCCL_BUFFSIZE" "${DEEPEP_HCCL_BUFFSIZE:-unset}"

if [[ $platform == a3 ]]; then
    a3_args=(--num-processes 4 --num-experts 64)
    run_case 'A3 INT8' "$fused_test" "${a3_args[@]}"
    run_case 'A3 random route drop' "$fused_test" "${a3_args[@]}" \
        --num-tokens 48 --topk-drop-prob 0.3
    run_case 'A3 fixed-column route drop' "$fused_test" "${a3_args[@]}" \
        --num-tokens 48 --topk-drop-col 3
    run_case 'A3 single destination rank top-k=1' "$fused_test" "${a3_args[@]}" \
        --num-tokens 48 --num-topk 1 --dst-ranks 1
    run_case 'A3 distinct experts on selected destination ranks' "$fused_test" "${a3_args[@]}" \
        --num-tokens 48 --num-topk 4 --dst-ranks 0,0,2
    run_case 'A3 uneven token counts' "$fused_test" "${a3_args[@]}" \
        --num-tokens 32 --num-token-jitter 5
    run_case 'A3 total random drop with a fixed column' "$fused_test" "${a3_args[@]}" \
        --num-tokens 48 --num-topk 2 --topk-drop-prob 1 --topk-drop-col 0
else
    a5_args=(--num-processes 4 --num-warmups 3 --num-tests 10)
    run_case 'A5 MXFP8 E4M3' "$fused_test" "${a5_args[@]}" --quant fp8_e4m3
    run_case 'A5 fixed-column route drop' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --num-tokens 32 --num-experts 32 --num-topk 2 --topk-drop-col 0
    run_case 'A5 MXFP8 E5M2 top-k=1' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e5m2 --num-tokens 2 --num-experts 32 --num-topk 1
    run_case 'A5 single source rank' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --num-experts 32 --num-topk 8 --single-source-rank 1
    run_case 'A5 selected destination ranks' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --num-experts 32 --num-topk 4 --dst-ranks 1,3
    run_case 'A5 uneven token counts' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --num-experts 32 --num-topk 8 --num-token-jitter 5
    run_case 'A5 MXFP4' "$fused_test" "${a5_args[@]}" --quant fp4_e2m1
    run_case 'A5 fixed profile cases' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --fixed-profile-cases
    run_case 'A5 NZ weights' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --num-experts 32 --num-topk 8 --weight-format NZ
    run_case 'A5 random profile cases' "$fused_test" "${a5_args[@]}" \
        --quant fp8_e4m3 --random-profile-cases
    run_case 'A5 SiTU' "$fused_test" "${a5_args[@]}" --quant fp8_e4m3 --activation situ
    run_case 'A5 fused NPU Event timing' "$fused_test" "${a5_args[@]}" --quant fp8_e4m3 --event-timing
fi

printf '\n%s summary: %d passed, %d failed\n' "$platform" "$passed" "${#failed_cases[@]}"
if (( ${#failed_cases[@]} > 0 )); then
    printf '  %s\n' "${failed_cases[@]}" >&2
    exit 1
fi
