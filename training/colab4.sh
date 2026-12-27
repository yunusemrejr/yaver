#!/usr/bin/env bash
# IPv4-enforced wrapper for Google Colab CLI (avoids IPv6 hangs on Ubuntu)
set -euo pipefail

COLAB_BIN="$(command -v colab || echo "${HOME}/.local/bin/colab")"
if [[ ! -x "${COLAB_BIN}" ]]; then
    echo "Error: colab CLI not found at ${COLAB_BIN}" >&2
    exit 1
fi
PY_BIN="$(head -n 1 "${COLAB_BIN}" | sed 's/^#!//')"
exec "${PY_BIN}" -c '
import socket, sys
orig = socket.getaddrinfo
def ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
    return orig(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = ipv4_only
from colab_cli.cli import app
sys.argv = ["colab"] + sys.argv[1:]
app()
' "$@"
