#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/build/yaver"

need_build=0
if [[ ! -x "${BIN}" ]]; then
    need_build=1
elif [[ "${SCRIPT_DIR}/Makefile" -nt "${BIN}" ]]; then
    need_build=1
elif [[ -n "$(find "${SCRIPT_DIR}/src" -type f -newer "${BIN}" -print -quit 2>/dev/null)" ]]; then
    need_build=1
fi

if [[ "${need_build}" -eq 1 ]]; then
    make -C "${SCRIPT_DIR}" -j4
fi

export COLORTERM="${COLORTERM:-truecolor}"
exec "${BIN}" "$@"
