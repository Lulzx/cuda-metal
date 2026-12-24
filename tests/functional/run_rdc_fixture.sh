#!/usr/bin/env bash
# Build one self-checking .cu as relocatable device code, which kernels that
# launch kernels need, and run it on the GPU.
set -euo pipefail

ROOT_DIR="${1:?}"
BUILD_DIR="${2:?}"
NAME="${3:?}"
EXPECT_PATTERN="${4:?}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=tests/cuda_projects/_common.sh
source "${ROOT_DIR}/tests/cuda_projects/_common.sh"

if ! cumetal_cuda_projects_check_prereqs "${ROOT_DIR}"; then
    exit 77
fi

OUT_DIR="${BUILD_DIR}/${NAME}"
OBJECT="${OUT_DIR}/${NAME}.o"
LIBRARY_DIR="${CUMETAL_BUILD_DIR:-${ROOT_DIR}/build}"
mkdir -p "${OUT_DIR}"
rm -f "${OBJECT}"
export CUMETAL_CUDA_PROJECT_EXTRA_DEVICE_FLAGS="--no-offload-new-driver -fgpu-rdc"
# The helper's link step fails until the registration stub is renamed below.
cumetal_cuda_projects_compile_link \
    "${ROOT_DIR}" "${SCRIPT_DIR}/fixtures" "${OUT_DIR}" "${NAME}.cu" "${NAME}.unlinked" || true
if [[ ! -f "${OBJECT}" ]]; then
    echo "FAIL: compiling ${NAME}.cu produced no object"
    exit 1
fi

# An RDC object names its registration stub with a per-module hash; the runtime
# exports the plain symbol.
STUB="$(nm -u "${OBJECT}" | sed -nE 's/.*(__cudaRegisterLinkedBinary__nv_[[:alnum:]_]+).*/_\1/p' | head -1)"
if [[ -z "${STUB}" ]]; then
    echo "FAIL: RDC object has no linked-binary registration symbol"
    exit 1
fi
"$(dirname "${CLANG_BIN}")/llvm-objcopy" \
    --redefine-sym "${STUB}=___cudaRegisterLinkedBinary" "${OBJECT}"
xcrun clang++ "${OBJECT}" -L"${LIBRARY_DIR}" -lcumetal -Wl,-rpath,"${LIBRARY_DIR}" \
    -o "${OUT_DIR}/${NAME}"

RUN_OUTPUT="$("${OUT_DIR}/${NAME}" 2>&1)" || {
    echo "${RUN_OUTPUT}"
    exit 1
}
echo "${RUN_OUTPUT}"
grep -Fxq "${EXPECT_PATTERN}" <<<"${RUN_OUTPUT}" || {
    echo "FAIL: expected output line not found: ${EXPECT_PATTERN}"
    exit 1
}
