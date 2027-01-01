# HomeLabAIsrv

One AI address for the whole home lab.

![The home lab's boards and tools sharing a pie around an AI chip](docs/images/homelab-ai-party.jpg)

The **hub** (for example `ai.example.com`) takes every app's AI requests, queues them so no machine gets overloaded,
and sends each one to a **node**, a lab machine that runs models, or to an external vendor such as Claude or Gemini.
It keeps track of tokens, cost and timing for later analysis. Apps, the hub and the nodes all speak OpenAI's API; vendors are called the
way they expect.

```
apps ──► ai.example.com (hub) ──┬─► npu-node.ai.example.com     rkllm on a Rockchip NPU   chat
                                ├─► gpu-node.ai.example.com     Ollama on a GPU           chat
                                ├─► cpu-node.ai.example.com     Ollama on the CPU         embeddings
                                ├─► riscv-node.ai.example.com   ONNX on a RISC-V board    embeddings
                                └─► Anthropic, Gemini, DeepSeek, Kimi
```

## Status

Early: phase 7 of 9 ([plan](docs/PLAN.md)). Nodes run models: chat, completions and embeddings in OpenAI's format, on
the Rockchip NPU, the RV2's ONNX runtime and Ollama. The hub takes apps' requests with app keys, in OpenAI's API or
Ollama's, queues them for the nodes, and records each one in PostgreSQL. It also sends them to Claude, Gemini,
DeepSeek and Kimi when an app names them, with the cost of each and a spending cap per key ([vendors](docs/vendors.md)). Long jobs can go in as batches, in the form of OpenAI's
Batch API: the hub runs them when the nodes have time ([batches](docs/batches.md)). A web console shows usage and
costs, and manages app keys, nodes, vendors, prices and batches ([console](docs/console.md)).

## Hardware

Built and tested on single-board computers, so their AI accelerators are easy to use from any app:

| Board | Runs models with | Good for | Status |
|---|---|---|---|
| Orange Pi 5 Plus (Rockchip RK3588) | rkllm on the 6 TOPS NPU (`.rkllm` models, Rockchip's runtime 1.3) | chat, vision | phase 3 |
| Orange Pi RV2 (SpacemiT K1, `riscv64`) | ONNX Runtime GenAI, in Orange Pi's model layout | embeddings, small chat models | phase 3 |
| Any ARM or x86 machine | Ollama on the CPU | embeddings, small chat models | phase 3 |
| PC with a GPU | Ollama; Hugging Face Transformers later | chat with larger models, embeddings, vision, tool calls, batch jobs | Ollama: phase 3; Transformers: phase 9 |

The hub itself is light enough for any of them; an always-on board such as the Orange Pi RV2 works well.

## Quick start

On each machine, in `/srv/HomeLabAIsrv`:

```bash
git clone https://github.com/holz-one/HomeLabAIsrv.git /srv/HomeLabAIsrv
cd /srv/HomeLabAIsrv
sudo ./install.sh --role node --allow 192.168.1.0/24 --start-at-boot   # or --role hub, or --role both
curl http://127.0.0.1:8801/health
```

`--allow` is your lab network; without it only the machine itself can connect. The installer shows the node's key
once: keep it for the hub. The hub needs PostgreSQL. Then, on the hub:

```bash
.venv/bin/python -m homelab_ai hub add-node npu-node http://192.168.1.12:8801   # asks for the node's key
.venv/bin/python -m homelab_ai app new notes                                    # an app key, shown once
curl -H "Authorization: Bearer hla_..." http://127.0.0.1:8800/v1/models
```

## Documentation

| | |
|---|---|
| [Installation](docs/installation.md) | Roles, `install.sh` options, services, updating and removing |
| [Configuration](docs/configuration.md) | Every setting in `config.yaml` |
| [Keys and access](docs/keys.md) | Node and app keys, networks, how requests are checked |
| [The hub](docs/hub.md) | Its database, adding nodes, app keys, model names, the queue, usage records |
| [Vendors](docs/vendors.md) | Claude, Gemini, DeepSeek and Kimi accounts, prices, spending caps, what is translated |
| [Console](docs/console.md) | The hub's web page for usage, costs, app keys, nodes, vendors, prices and batches |
| [Batches](docs/batches.md) | Jobs of many requests, run behind interactive work: `/v1/files` and `/v1/batches` |
| [API](docs/api.md) | The addresses a node and the hub answer |
| [Development](docs/development.md) | Code layout, tests, CI |
| [Plan](docs/PLAN.md) | The design, decisions and phases |

Needs Python 3.11 or newer on Linux. Everything installs on `aarch64` and `riscv64` boards
(such as the Orange Pi RV2) without compiling.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
