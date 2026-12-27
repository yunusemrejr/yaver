#!/usr/bin/env bash
# Install YAVER native Ubuntu/Linux desktop launcher (.desktop + SVG mascot icon)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
BIN_DIR="${HOME}/.local/bin"

mkdir -p "${APP_DIR}" "${ICON_DIR}" "${BIN_DIR}"

cp "${SCRIPT_DIR}/assets/yaver.svg" "${ICON_DIR}/yaver.svg"

cat > "${APP_DIR}/yaver.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=YAVER
GenericName=Offline Local AI Assistant
Comment=Yunus's Agent for Verification, Execution and Research — Native C++20 TUI Assistant
Exec="${SCRIPT_DIR}/run.sh" %F
Icon=yaver
Terminal=true
Categories=Development;Utility;System;
Keywords=ai;assistant;tui;yaver;offline;cpp;agent;verification;execution;research;penguinapps;
StartupNotify=true
StartupWMClass=yaver
EOF

ln -sf "${SCRIPT_DIR}/run.sh" "${BIN_DIR}/yaver"
chmod +x "${SCRIPT_DIR}/run.sh" "${SCRIPT_DIR}/install_launcher.sh" "${APP_DIR}/yaver.desktop"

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
