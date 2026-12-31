#!/usr/bin/env bash
# Adds vendor accounts to the hub; each key is asked for, hidden, and never shown.
#
#   scripts/add-vendor.sh claude gemini deepseek kimi     the vendor's kind comes from the name
#   scripts/add-vendor.sh work=anthropic                  another name: NAME=KIND
#   HOMELAB_HUB=user@hub-host scripts/add-vendor.sh kimi  from another machine: runs it on the hub over ssh
#
# Kinds: anthropic (claude), gemini (google), deepseek, kimi (moonshot). Run it in a terminal: the key is typed there.
set -euo pipefail

if [ $# -eq 0 ]; then
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

if [ -n "${HOMELAB_HUB:-}" ]; then
    dir="${HOMELAB_HUB_DIR:-/srv/HomeLabAIsrv}"
    exec ssh -t "$HOMELAB_HUB" "cd $(printf %q "$dir") && scripts/add-vendor.sh $(printf '%q ' "$@")"
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -t 0 ] || { echo "Run this in a terminal, so the key can be typed without showing it." >&2; exit 1; }

status=0
for arg in "$@"; do
    name="${arg%%=*}"
    kind="${arg#*=}"
    if [ "$kind" = "$arg" ]; then
        case "$name" in
            claude|anthropic) kind=anthropic ;;
            gemini|google)    kind=gemini ;;
            deepseek)         kind=deepseek ;;
            kimi|moonshot)    kind=kimi ;;
            *) echo "$name: which vendor is it? Use $name=anthropic, =gemini, =deepseek or =kimi" >&2; status=1; continue ;;
        esac
    fi
    echo "== $name ($kind)"
    .venv/bin/python -m homelab_ai hub add-vendor "$name" --kind "$kind" || status=1
done
exit $status
