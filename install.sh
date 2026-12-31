#!/usr/bin/env bash
# Installs HomeLabAIsrv on this machine as a node, the hub, or both.
#
#   sudo ./install.sh --role node --allow 192.168.1.0/24 [--name gpu-node] [--start-at-boot]
#   sudo ./install.sh --role hub  --allow 192.168.1.0/24 [--start-at-boot]
#
# Safe to run again: it keeps config.yaml and the node's key, and only sets the role.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_USER="${SUDO_USER:-$(id -un)}"
ROLE=""
NAME=""
ALLOW=()
MODELS_DIR=""
WHEELS=()
START_AT_BOOT=false
INSTALL_SERVICE=true

usage() {
    cat << EOF
Usage: sudo $0 --role node|hub|both [options]

  --role <role>      node: runs this machine's models. hub: the AI address for apps. both: one machine, two services
  --name <name>      The node's name (default: this machine's host name), as in <name>.ai.example.com
  --allow <cidr>     A network that may connect, such as your lab's 192.168.1.0/24. Repeat for more.
                     Without it, only this machine can
  --user <user>      Who the services run as (default: ${APP_USER})
  --models-dir <dir> Where the node's models are (default: models/ here): one folder per backend, rv2 and rkllm
  --wheel <file>     Also install this Python wheel, such as Orange Pi's onnxruntime_genai for the RV2. Repeatable
  --start-at-boot    Start the services when the machine starts
  --no-service       Only set up Python and config.yaml; no systemd services
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --role) ROLE="${2:-}"; shift 2 ;;
        --name) NAME="${2:-}"; shift 2 ;;
        --allow) ALLOW+=(--allow "${2:-}"); shift 2 ;;
        --models-dir) MODELS_DIR="${2:-}"; shift 2 ;;
        --wheel) WHEELS+=("$(realpath "${2:-}")"); shift 2 ;;
        --user) APP_USER="${2:-}"; shift 2 ;;
        --start-at-boot) START_AT_BOOT=true; shift ;;
        --no-service) INSTALL_SERVICE=false; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

case "$ROLE" in node|hub|both) ;; *) echo "Choose --role node, hub or both." >&2; usage >&2; exit 1 ;; esac
[ "$(id -u)" -eq 0 ] || { echo "Run this with sudo." >&2; exit 1; }
id "$APP_USER" >/dev/null 2>&1 || { echo "There is no user ${APP_USER}." >&2; exit 1; }
APP_GROUP="$(id -gn "$APP_USER")"
as_user() { sudo -u "$APP_USER" -H "$@"; }

python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is needed." >&2; exit 1; }

# -- Python packages ------------------------------------------------------------
VENV="${APP_DIR}/.venv"
USER_HOME="$(getent passwd "$APP_USER" | cut -d: -f6)"
UV="$(command -v uv || true)"
[ -z "$UV" ] && [ -x "${USER_HOME}/.local/bin/uv" ] && UV="${USER_HOME}/.local/bin/uv"
chown -R "$APP_USER:$APP_GROUP" "$APP_DIR"
if [ -n "$UV" ]; then
    [ -x "${VENV}/bin/python" ] || as_user "$UV" venv -q "$VENV"
    as_user "$UV" pip install -q --python "${VENV}/bin/python" -r "${APP_DIR}/requirements.txt"
else
    [ -x "${VENV}/bin/python" ] || as_user python3 -m venv "$VENV"
    as_user "${VENV}/bin/pip" install -q -r "${APP_DIR}/requirements.txt"
fi
pip_install() {
    if [ -n "$UV" ]; then as_user "$UV" pip install -q --python "${VENV}/bin/python" "$@"; else as_user "${VENV}/bin/pip" install -q "$@"; fi
}
if [ "${#WHEELS[@]}" -gt 0 ]; then
    for wheel in "${WHEELS[@]}"; do [ -r "$wheel" ] || { echo "Can't read the wheel ${wheel}." >&2; exit 1; }; done
    pip_install "${WHEELS[@]}"
fi
if [ "$ROLE" != hub ] && [ "$(uname -m)" = riscv64 ]; then
    # Embedding models of the rv2 backend. PyPI has no riscv64 wheels of these, so they compile (for a long time,
    # and tokenizers needs Rust): only when missing. --wheel can bring ones built before.
    "${VENV}/bin/python" -c "import numpy, tokenizers" 2>/dev/null || pip_install numpy tokenizers
    "${VENV}/bin/python" -c "import onnxruntime_genai" 2>/dev/null \
        || echo "Note: onnxruntime_genai is missing, so the rv2 backend can't run chat models. Install Orange Pi's wheel with --wheel."
    "${VENV}/bin/python" -c "import onnxruntime" 2>/dev/null \
        || echo "Note: onnxruntime is missing, so the rv2 backend can't run embedding models. Install Orange Pi's ky_ort wheel with --wheel."
fi
echo "Python packages are installed in ${VENV}."

# -- Settings and the node's key --------------------------------------------------
cd "$APP_DIR"
as_user "${VENV}/bin/python" -m homelab_ai setup --role "$ROLE" --name "$NAME" "${ALLOW[@]}" --models-dir "$MODELS_DIR"
if [ "$ROLE" != hub ]; then
    as_user "${VENV}/bin/python" -m homelab_ai node init
fi

# -- The hub's database ------------------------------------------------------------
if [ "$ROLE" != node ]; then
    DATABASE="$(as_user "${VENV}/bin/python" -c "from homelab_ai import config; print(config.load()['hub']['database'])")"
    if [ "$DATABASE" = "postgresql:///homelab_ai" ]; then
        # The default: PostgreSQL on this machine, reached over its socket as the service's user (no password).
        command -v psql >/dev/null || { echo "The hub needs PostgreSQL: sudo apt install postgresql" >&2; exit 1; }
        if ! sudo -u postgres psql -tAc "SELECT 1 FROM pg_roles WHERE rolname = '${APP_USER}'" | grep -q 1; then
            sudo -u postgres createuser "$APP_USER"
        fi
        if ! sudo -u postgres psql -tAc "SELECT 1 FROM pg_database WHERE datname = 'homelab_ai'" | grep -q 1; then
            sudo -u postgres createdb -O "$APP_USER" homelab_ai
            echo "Made the database homelab_ai, owned by ${APP_USER}."
        fi
    fi
    # The master key, outside the repo: readable by root and the service's group only.
    MASTER="$(as_user "${VENV}/bin/python" -c "from homelab_ai import config; print(config.resolve(config.load()['hub']['master_key_file']))")"
    if [ ! -s "$MASTER" ]; then
        if [[ "$MASTER" == "${APP_DIR}"/* ]]; then
            as_user "${VENV}/bin/python" -m homelab_ai hub init --make-key >/dev/null
        else
            install -d -m 0750 -o root -g "$APP_GROUP" "$(dirname "$MASTER")"
            (umask 0137 && python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$MASTER")
            chown "root:${APP_GROUP}" "$MASTER"
            echo "Made the hub's master key in ${MASTER}. Keep a copy somewhere safe."
        fi
    fi
    as_user "${VENV}/bin/python" -m homelab_ai hub init
fi

[ "$INSTALL_SERVICE" = true ] || { echo "Done; no services installed (--no-service)."; exit 0; }

# -- Services ------------------------------------------------------------------------
write_unit() {  # $1 = node | hub
    local after="network-online.target"
    [ "$1" = hub ] && systemctl list-unit-files postgresql.service >/dev/null 2>&1 && after="${after} postgresql.service"
    cat << EOF > "/etc/systemd/system/homelab-ai-$1.service"
[Unit]
Description=HomeLabAIsrv $1
After=${after}
Wants=network-online.target

[Service]
Type=simple
User=${APP_USER}
Group=${APP_GROUP}
WorkingDirectory=${APP_DIR}
Environment=PYTHONUNBUFFERED=1
ExecStart=${VENV}/bin/python -m homelab_ai serve $1
Restart=always
RestartSec=3s
NoNewPrivileges=true
PrivateTmp=true
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF
}

port_of() {  # $1 = node | hub
    as_user "${VENV}/bin/python" -c "from homelab_ai import config; print(config.parse_listen(config.load()['$1']['listen'])[1])"
}

WANTED=()
case "$ROLE" in node) WANTED=(node) ;; hub) WANTED=(hub) ;; both) WANTED=(node hub) ;; esac
for service in node hub; do
    if [[ " ${WANTED[*]} " != *" $service "* ]] && [ -f "/etc/systemd/system/homelab-ai-${service}.service" ]; then
        systemctl disable --now "homelab-ai-${service}.service" >/dev/null 2>&1 || true
        rm -f "/etc/systemd/system/homelab-ai-${service}.service"
        echo "Removed homelab-ai-${service}.service: this machine is no longer a ${service}."
    fi
done
for service in "${WANTED[@]}"; do write_unit "$service"; done
systemctl daemon-reload

for service in "${WANTED[@]}"; do
    if [ "$START_AT_BOOT" = true ]; then
        systemctl enable "homelab-ai-${service}.service" >/dev/null 2>&1
    else
        systemctl disable "homelab-ai-${service}.service" >/dev/null 2>&1 || true
    fi
    systemctl restart "homelab-ai-${service}.service"
    PORT="$(port_of "$service")"
    HEALTHY=false
    for _ in $(seq 1 15); do
        sleep 1
        if curl -fs "http://127.0.0.1:${PORT}/health" >/dev/null; then HEALTHY=true; break; fi
    done
    if [ "$HEALTHY" = true ]; then
        echo "homelab-ai-${service}.service is running on port ${PORT} ($([ "$START_AT_BOOT" = true ] && echo "starts" || echo "does not start") at boot)."
    else
        echo "homelab-ai-${service}.service did not answer on port ${PORT}. Its log:" >&2
        journalctl -u "homelab-ai-${service}.service" -n 20 --no-pager >&2 || true
        exit 1
    fi
done
