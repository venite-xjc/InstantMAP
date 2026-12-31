#!/usr/bin/env bash
# Double-click on macOS, or run in a Linux desktop terminal.
set -eo pipefail
cd "$(dirname "$0")"
umask 077
if [[ -f .launch.env ]]; then source .launch.env; fi
port="${IMAP_PORT:-17501}"
gpu="${IMAP_GPU:-0}"
args=(--gpu "$gpu" --port "$port" --phone-port "${IMAP_PHONE_PORT:-17502}" --open)
for dir in "${IMAP_INPUTS[@]}"; do args+=(--input-root "$dir"); done
if [[ -n "${IMAP_OUTPUT:-}" ]]; then args+=(--output-root "$IMAP_OUTPUT"); fi
if [[ -n "${IMAP_STATE:-}" ]]; then args+=(--state "$IMAP_STATE"); fi
if [[ "${IMAP_NO_PHONE:-0}" == 1 ]]; then args+=(--no-phone); fi
for dir in "${IMAP_SAVE_ROOTS[@]}"; do
    if [[ -n "$dir" ]]; then args+=(--save-root "$dir"); fi
done
if [[ -n "${IMAP_PHONE_IP:-}" ]]; then args+=(--phone-ip "$IMAP_PHONE_IP"); fi
if [[ -n "${IMAP_PHONE_INTERFACE:-}" ]]; then args+=(--phone-interface "$IMAP_PHONE_INTERFACE"); fi
if [[ -n "${IMAP_CERT:-}" ]]; then args+=(--cert "$IMAP_CERT" --key "$IMAP_KEY"); fi
if python3 - "$port" <<'PY'
from http.client import HTTPConnection
import sys, json, webbrowser
try:
    c=HTTPConnection('127.0.0.1',int(sys.argv[1]),timeout=2)
    c.request('GET','/health')
    if json.load(c.getresponse())['product']!='InstantMAP':raise SystemExit(1)
except Exception:raise SystemExit(1)
webbrowser.open('http://127.0.0.1:'+sys.argv[1]+'/')
PY
then exit 0; fi
if [[ -n "${IMAP_SSH:-}" ]]; then
    exec python3 -Bu -m instantmap connect "$IMAP_SSH" --project "${IMAP_PROJECT:-code/InstantMAP}" --start "${args[@]}"
elif [[ "$(uname)" == Darwin && "$(uname -m)" != arm64 ]]; then
    echo 'Set IMAP_SSH in .launch.env to your Linux GPU host. See docs/INSTALL.md.'
    exit 1
fi
exec bin/instantmap serve "${args[@]}"
