# Installation

The same repo goes in `/srv/HomeLabAIsrv` on every machine. What runs there depends on its role:

| Role | Runs | Port | Service |
|---|---|---|---|
| `node` | this machine's models, for the hub only | 8801 | `homelab-ai-node` |
| `hub` | the AI address for apps | 8800 | `homelab-ai-hub` |
| `both` | both, as two services | 8800, 8801 | both |

A small, always-on machine is a good hub; it can also be a node. Every other machine with models is a `node`.

## Install

Needs Linux, Python 3.11 or newer, `curl`, and `sudo`. `uv` is used if it is installed (`~/.local/bin/uv` or on the
`PATH`); otherwise `python3 -m venv` and `pip`.

```bash
git clone https://github.com/holz-one/HomeLabAIsrv.git /srv/HomeLabAIsrv
cd /srv/HomeLabAIsrv
sudo ./install.sh --role node --allow 192.168.1.0/24 --start-at-boot
```

| Option | Meaning |
|---|---|
| `--role node\|hub\|both` | Required. What this machine runs |
| `--allow <cidr>` | A network that may connect, such as your lab's `192.168.1.0/24`. Repeat it for more. Without it, only the machine itself can connect |
| `--name <name>` | The node's name, as in `<name>.ai.example.com`. Default: the host name |
| `--user <user>` | Who the services run as. Default: the user who ran `sudo` |
| `--start-at-boot` | Start the services when the machine starts |
| `--no-service` | Only set up Python, `config.yaml` and the key; no systemd services |

The installer:

1. installs the Python packages in `.venv`
2. writes `config.yaml` from `config.example.yaml`, or sets the role, name and `--allow` networks in an existing one
3. on a node, makes its key if it has none, and shows it once
4. writes and starts the systemd services, removes the one for a role the machine no longer has, and checks that each answers `/health`

Running it again is safe: `config.yaml`, your changes to it, and the node's key are kept.

## Services

```bash
systemctl status homelab-ai-node
sudo systemctl restart homelab-ai-node     # after changing config.yaml
journalctl -u homelab-ai-node -f
```

The same for `homelab-ai-hub`.

## Updating

```bash
cd /srv/HomeLabAIsrv && git pull
sudo ./install.sh --role node --allow 192.168.1.0/24 --start-at-boot
```

## Removing

```bash
sudo systemctl disable --now homelab-ai-node homelab-ai-hub
sudo rm -f /etc/systemd/system/homelab-ai-node.service /etc/systemd/system/homelab-ai-hub.service
sudo systemctl daemon-reload
sudo rm -rf /srv/HomeLabAIsrv
```
