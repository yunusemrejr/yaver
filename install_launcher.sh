#!/usr/bin/env bash
# Install YAVER native Ubuntu/Linux desktop launcher (.desktop + SVG mascot icon)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
BIN_DIR="${HOME}/.local/bin"
SHARE_DIR="${HOME}/.local/share/yaver"

mkdir -p "${APP_DIR}" "${ICON_DIR}" "${BIN_DIR}" "${SHARE_DIR}"

cp "${SCRIPT_DIR}/assets/yaver.svg" "${ICON_DIR}/yaver.svg"

cat > "${APP_DIR}/yaver.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=YAVER
GenericName=Offline Local AI Assistant
Comment=Yunus's Agent for Verification, Execution and Research — Native C++20 TUI Assistant
Exec=env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 "${SCRIPT_DIR}/run.sh" %F
Icon=yaver
Terminal=true
Categories=Development;Utility;System;
Keywords=ai;assistant;tui;yaver;offline;cpp;agent;verification;execution;research;penguinapps;
StartupNotify=true
StartupWMClass=yaver
EOF

ln -sf "${SCRIPT_DIR}/run.sh" "${BIN_DIR}/yaver"
chmod +x "${SCRIPT_DIR}/run.sh" "${SCRIPT_DIR}/install_launcher.sh" "${APP_DIR}/yaver.desktop"

POPUP_BIN="${SCRIPT_DIR}/build/yaver-popup"
POPUP_INSTALLED=0
if [[ -x "${POPUP_BIN}" ]]; then
    install -m 755 "${POPUP_BIN}" "${BIN_DIR}/yaver-popup"
    POPUP_INSTALLED=1
fi

YKB_SRC="${SCRIPT_DIR}/data/library04Kn0wledge.ykb"
YKB_INSTALLED=0
if [[ -f "${YKB_SRC}" ]]; then
    install -m 644 "${YKB_SRC}" "${SHARE_DIR}/library04Kn0wledge.ykb"
    YKB_INSTALLED=1
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" 2>/dev/null || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" 2>/dev/null || true
fi

echo "[YAVER] Native Ubuntu launcher installed:"
echo "  Desktop entry: ${APP_DIR}/yaver.desktop"
echo "  Icon:          ${ICON_DIR}/yaver.svg"
echo "  CLI symlink:   ${BIN_DIR}/yaver"
if [[ "${POPUP_INSTALLED}" -eq 1 ]]; then
    echo "  Popup helper:  ${BIN_DIR}/yaver-popup"
fi
if [[ "${YKB_INSTALLED}" -eq 1 ]]; then
    echo "  Knowledge KB:  ${SHARE_DIR}/library04Kn0wledge.ykb"
fi
