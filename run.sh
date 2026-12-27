#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
BIN="${SCRIPT_DIR}/build/yaver"
POPUP_BIN="${SCRIPT_DIR}/build/yaver-popup"
POPUP_SRC="${SCRIPT_DIR}/src/popup/popup_helper.cpp"
POPUP_HDR="${SCRIPT_DIR}/src/popup/popup_protocol.hpp"

need_build=0
if [[ ! -x "${BIN}" ]]; then
    need_build=1
elif [[ "${SCRIPT_DIR}/Makefile" -nt "${BIN}" ]]; then
    need_build=1
elif [[ -n "$(find "${SCRIPT_DIR}/src" -type f -newer "${BIN}" -print -quit 2>/dev/null)" ]]; then
    need_build=1
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gtk+-3.0 webkit2gtk-4.1; then
    if [[ ! -x "${POPUP_BIN}" || "${POPUP_SRC}" -nt "${POPUP_BIN}" || "${POPUP_HDR}" -nt "${POPUP_BIN}" ]]; then
        need_build=1
    fi
fi

if [[ "${need_build}" -eq 1 ]]; then
    make -C "${SCRIPT_DIR}" -j4
fi

export COLORTERM="${COLORTERM:-truecolor}"
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
exec "${BIN}" "$@"
