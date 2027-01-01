# HomeLabAIsrv plan

One AI address for every app in the lab, in front of the lab's own AI machines and external AI vendors.
Started 2026-12-30; this file is updated as phases are done.

## Layout

```
apps ──► ai.example.com  (HUB: keys, routing, queue, usage, vendors, console)
             │  OpenAI's API in and out, HTTPS with the lab's own CA, over the lab network
             ├─► riscv-node.ai.example.com   node: ONNX on a RISC-V board      mostly embedding models
             ├─► cpu-node.ai.example.com     node: Ollama on the CPU (4 GB)    mostly embedding models
             ├─► npu-node.ai.example.com     node: rkllm on a Rockchip NPU     chat
             ├─► gpu-node.ai.example.com     node: Ollama + Hugging Face on a GPU
             └─► Anthropic / Gemini / OpenAI, each through its own native API
```

The lab this is built for:

| Machine | Role |
|---|---|
| Orange Pi RV2 (`riscv64`) | hub + node (onnx). Also runs PostgreSQL, a reverse proxy and DNS |
| Orange Pi 5 Plus (RK3588) | node (rkllm on the NPU) |
| Small 4 GB ARM board | node (Ollama, CPU) |
| PC with a GPU | node (Ollama / Hugging Face) |

The lab network is for the lab only: every machine reaches the internet over its own connection.

The same repo is installed in `/srv/HomeLabAIsrv` on every machine; `install.sh --role node|hub|both` picks what runs.

| Service | Port | Unit |
|---|---|---|
| Hub | 8800 | `homelab-ai-hub.service` |
| Node | 8801 | `homelab-ai-node.service` |

## Decisions

- **Every app reaches AI through the hub**, with a key of its own. Nodes answer only the hub.
- **OpenAI's API everywhere inside the lab** (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`).
  The hub also answers Ollama's `/api/*` for apps that only speak that. Vendors are called the way they expect:
  Anthropic's Messages API, Gemini's `generateContent` / `embedContent`.
- **Ollama is a node backend** on every machine that runs it; the node puts its models next to its own.
- **Model names carry where they run**: `local/qwen3-1.7b` (any node that has it), `claude/claude-sonnet-5-6`,
  `gemini/gemini-2.5-flash`. A request never goes to a vendor unless it names a vendor model.
- **PostgreSQL for the hub** (its own database, `homelab_ai`, on the hub's machine). The queue needs many writers at once, which
  `SELECT … FOR UPDATE SKIP LOCKED` and `LISTEN/NOTIFY` handle and SQLite doesn't; usage data is for analysis later,
  which DuckLakeHouse can read from there. Nodes need no database.
- **Apache License 2.0**: lets nodes load closed libraries such as Rockchip's `librkllmrt.so`, which GPL-3 would make
  murky, and grants patent rights.
- **Starlette + uvicorn + httpx**, no FastAPI: pure Python, so it installs on riscv64 without compiling Rust
  (pydantic-core). The hub holds many streams while requests wait in the queue, which suits an async server.

## Keys

| Key | Looks like | Made by | Used by | Kept as |
|---|---|---|---|---|
| Node key | `hln_<id>_<secret>` | the node: `python -m homelab_ai node init` | the hub, to call that node | node: SHA-256 hash in `state/node_key.json`. Hub: encrypted with pgcrypto |
| App key | `hla_<id>_<secret>` | the hub: `app new` now, its console in phase 7 | each app | hub: hash only |
| Vendor keys | the vendor's | you, in the hub's console | the hub | hub: encrypted, like the nodes' keys |

The hub's master key is a file outside the repo, `/etc/homelab-ai/hub_master.key` (root, readable by the service's
group); it never goes into the database.
The keys are encrypted in PostgreSQL (`pgp_sym_encrypt`), because the `cryptography` package has no `riscv64` wheel.

A key is shown once, when it is made. App keys get limits: which models or vendors, priority (interactive or batch),
requests per minute, requests at once, and a spending cap on vendors per day or month.

## Database (hub)

- `app_keys`, `nodes`, `vendor_accounts`: who, and their limits
- `models`: each model in each place, with capabilities (chat, embeddings, vision, tools), context length, and a public name
- `prices`: per model and per million tokens (input, output, cache read, cache write), dated so old costs stay right
- `jobs`: batch jobs (phase 6): status, priority, target, attempts, times. Interactive requests wait in the hub's
  memory instead, with the app's connection: one hub process holds them, and each one's wait is kept in `requests`
- `requests`: one row per call: key, model, node or vendor, tokens (input, output, cached, reasoning), cost, queue wait,
  time to first token, total time, finish reason, error. Partitioned by month.
- `request_bodies`: prompts and replies, only for keys whose `keep_bodies` is `full`; the default, `none`, keeps only the
  counts and times in `requests`

## Queue and routing

- Every request becomes a job. Interactive jobs come first, and the hub holds the client's connection while it waits;
  past a time limit the client gets `429` with `Retry-After`.
- Each node says how many requests it takes at once (an RK3588 NPU: 1). Each vendor has its own limits.
- A model in several places goes to the healthy node with the best priority, and to the next only when that one is
  full. The hub checks the nodes every few seconds.
- Embedding models that several nodes share by name are pooled only when their vectors agree (the embedding guard).
- Batch API in OpenAI's form (`/v1/files`, `/v1/batches`). Batches run when interactive work is quiet, or in a set window;
  large vendor batches can go to the vendors' own batch APIs, which cost less.

## Phases

1. ~~Rename DuckLakeHouse's `aisrv` services to `ducklakehouse`~~: done, DuckLakeHouse PR #26
2. ~~This repo: settings, keys, `install.sh --role`, a node and a hub that answer `/health`~~: done
3. ~~Node: move `ai_backends/` from DuckLakeHouse (rv2, rkllm, huggingface) and add Ollama; `/v1/*`; slots in
   `/node/status`. Install on the NPU, RISC-V and CPU nodes~~: done
4. ~~Hub: PostgreSQL schema, app keys, node registry, proxying with streaming, queue for interactive requests, usage
   records, Ollama's `/api/*`; the embedding guard and node priorities~~: done, installed on the hub's machine
5. ~~Vendors: Anthropic, Gemini, DeepSeek and Kimi adapters, the price table, spending caps~~: done
   ([vendors](vendors.md)), installed on the hub's machine
6. ~~Batch API~~: done, `/v1/files` and `/v1/batches`, run by the hub behind interactive work ([batches](batches.md)).
   Later: the vendors' own batch APIs, at half price
7. ~~Hub console: keys, nodes, vendors, usage and costs~~: done ([console](console.md)): admin keys with an authenticator
   app's codes, remembered browsers, sessions, a log of changes. Node and vendor keys stay in the terminal
8. **Move DuckLakeHouse and the apps to the hub** ← now
   - ~~DuckLakeHouse's own AI code removed~~ (`aisrv.py`, `ai_backends/`, `ollama_api.py`, `model_downloads.py`, the model
     download pages): its `/v1/*` and `/api/*` are a thin proxy to the hub with one app key (`AI_HUB_KEY`), so apps that
     point there keep working. Its `ai` schema is no longer created; the old tables stay until dropped by hand
   - Next: point each app (Open WebUI and the lab's own apps) at the hub with a key of its own, then remove the proxy
9. The GPU node

DNS (records for the hub and `*.ai.<your domain>`) and certificates (the lab's own CA, which DuckLakeHouse
manages) come with phases 3 and 4.

## Open questions

- ~~How much do usage records keep?~~ Set per app key: counts and times only (the default), or prompts and replies too
- ~~Does DuckLakeHouse keep a thin `/v1` proxy to the hub for a while, or do all apps move at once?~~ A thin proxy for
  now; apps move one at a time
