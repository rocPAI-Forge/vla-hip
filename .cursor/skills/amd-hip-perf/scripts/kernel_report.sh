#!/bin/bash
# Resource usage + instruction mix of HIP kernels in one source file.
#
#   kernel_report.sh SRC.hip KERNEL_REGEX [ARCH] [-- extra hipcc flags]
#
# Prints, for every kernel whose mangled name matches KERNEL_REGEX:
#   VGPRs, SGPRs, scratch bytes/lane, occupancy (waves/SIMD), LDS bytes
#   and the count of memory / matrix / sync instructions in its ISA.
# Red flags: ScratchSize > 0 (stack or spills in a hot loop), ds_swizzle /
# ds_bpermute / ds_load_u16 dominating ds_load_b128, v_wmma count small
# relative to LDS instructions, scratch_* anywhere.
set -euo pipefail
SRC=${1:?source .hip}
RE=${2:?kernel name regex (mangled, e.g. k_gemm_bf16_tiledILi128)}
ARCH=${3:-gfx1151}
shift $(( $# >= 3 ? 3 : $# ))
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
SRC=$(readlink -f "$SRC")
(cd "$W" && hipcc -std=c++17 -O3 --offload-arch="$ARCH" -c "$SRC" -o k.o --save-temps \
    -Rpass-analysis=kernel-resource-usage "${EXTRA[@]}" 2> remarks.txt) || {
    grep -E "error" "$W/remarks.txt" | head; exit 1; }
S=$(ls "$W"/*-hip-amdgcn-amd-amdhsa-"$ARCH".s)
sed 's/ \[-Rpass-analysis=kernel-resource-usage\]//' "$W/remarks.txt" | awk -v re="$RE" '
    /Function Name:/ { fn = $NF; show = (fn ~ re) }
    show && /VGPRs:|TotalSGPRs:|ScratchSize|Occupancy|LDS Size/ {
        sub(/.*remark: */, ""); printf "%s  %s\n", fn, $0 }'
for fn in $(grep -oE "^[_A-Za-z0-9]+:" "$S" | tr -d : | grep -E "$RE"); do
    echo "== $fn"
    awk -v f="$fn:" 'index($0, f) == 1 { on = 1 } on { print } on && /s_endpgm/ { exit }' "$S" |
        grep -oE "^\s+(ds_[a-z0-9_]+|v_wmma[a-z0-9_]+|v_mfma[a-z0-9_]+|scratch_[a-z0-9_]+|global_[a-z0-9_]+|buffer_[a-z0-9_]+|s_barrier|s_waitcnt|v_cndmask_b32|v_exp_f32|v_perm_b32)" |
        sort | uniq -c | sort -rn
done
