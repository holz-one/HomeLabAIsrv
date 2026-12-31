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
| `--models-dir <dir>` | Where the node's models are, if not in `models/` here: one folder per backend, `rv2` and `rkllm` |
| `--wheel <file>` | Also install this Python wheel. Repeat it for more. For the RV2's ONNX runtime, below |
| `--user <user>` | Who the services run as. Default: the user who ran `sudo` |
| `--start-at-boot` | Start the services when the machine starts |
| `--no-service` | Only set up Python, `config.yaml` and the key; no systemd services |

The installer:

1. installs the Python packages in `.venv`
2. writes `config.yaml` from `config.example.yaml`, or sets the role, name and `--allow` networks in an existing one
3. on a node, makes its key if it has none, and shows it once
4. writes and starts the systemd services, removes the one for a role the machine no longer has, and checks that each answers `/health`

Running it again is safe: `config.yaml`, your changes to it, and the node's key are kept.

## Models on each board

**Orange Pi 5 Plus and other RK3588 boards (NPU).** Needs Rockchip's runtime 1.3: `librkllmrt.so` (and
`librknnrt.so` for images) in `/usr/lib`. Put each model in its own folder: `models/rkllm/<name>/<file>.rkllm`, with
the vision encoder (`.rknn`) of a vision model next to it. Models made for another chip (`rk3576`, …) don't load.
`scripts/hf-dl.sh` downloads a file from Hugging Face. The NPU runs one request at a time; more wait in a queue of
`max_queue`.

**Orange Pi RV2 (`riscv64`, ONNX).** ONNX Runtime has no `riscv64` wheels on PyPI; Orange Pi ships two in its
`ky-ort` package: `onnxruntime_genai` for chat models, and `ky_ort` (which provides `onnxruntime`) for embedding
models. Give both to the installer:

```bash
sudo ./install.sh --role node --allow 192.168.1.0/24 --start-at-boot \
     --wheel /path/to/ky-ort/python/onnxruntime_genai-*.whl --wheel /path/to/ky-ort/python/ky_ort-*.whl
```

The installer adds `numpy` and `tokenizers`, which embedding models need, if they are missing. PyPI has no `riscv64`
wheels of them either, so they compile, which takes long and needs Rust for `tokenizers`. If another venv on the board
has them, `uv` reuses its build when you install the same versions first:
`uv pip install --python .venv/bin/python numpy==<version> tokenizers==<version>`. Models go in
`models/rv2/<org>/<model>/` with their `genai_config.json`. `scripts/rv2/convert_model.py` converts a Hugging Face
model on an `x86_64` Linux PC; `scripts/rv2/chat.py` tries one on the board.

**Ollama (any machine).** Install Ollama the usual way and pull models (`ollama pull nomic-embed-text`). The node
finds it at `http://127.0.0.1:11434`, or wherever `node.ai.ollama_url` says. If you set `OLLAMA_NUM_PARALLEL`, set
`node.ai.ollama_parallel` to the same number. Small embedding models such as `nomic-embed-text` or
`all-minilm` run well on a 4 GB board's CPU.

Check what a node found:

```bash
curl -H "Authorization: Bearer hln_..." http://localhost:8801/node/status
curl -H "Authorization: Bearer hln_..." http://localhost:8801/v1/models
```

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
