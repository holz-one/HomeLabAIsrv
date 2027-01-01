# The hub

The hub is the one AI address for the lab's apps. It checks each app's key, sends each request to a node that has the
model, waits in a queue when every such node is busy, and records every request for later analysis.

```
app ──(app key)──► hub ──(node key)──► node
                    │
                    └─► PostgreSQL: app keys, nodes, models, requests
```

## Setting it up

The hub needs PostgreSQL 13 or newer. On the hub's machine:

```bash
sudo apt install postgresql          # if it isn't there yet
sudo ./install.sh --role hub --allow 192.168.1.0/24 --start-at-boot     # or --role both, to be a node as well
```

With the default `hub.database` (`postgresql:///homelab_ai`), the installer makes a PostgreSQL role for the service's
user and a database `homelab_ai` that it owns. It also makes:

- **the master key**, in `/etc/homelab-ai/hub_master.key`, owned by root and readable by the service's group only
  (`0640`). It encrypts the nodes' keys in the database (with PostgreSQL's `pgcrypto`). It is kept outside the repo
  and never goes into the database, so a copy of either (for analysis, say) holds no usable keys. **Keep a copy
  somewhere safe**: without it, every node has to be added again.
- **the tables**, with `python -m homelab_ai hub init`. The hub also brings them up to date each time it starts.

For a database elsewhere, set `hub.database` to its address, such as
`postgresql://hub@db.example.com/homelab_ai` (a password goes in `~/.pgpass` of the service's user), make the database
yourself, and run `hub init`.

## Adding nodes

On each node, make a new key and copy it (it is shown once):

```bash
cd /srv/HomeLabAIsrv && .venv/bin/python -m homelab_ai node new-key
```

On the hub, add the node with its address. The key is asked for, so it doesn't end up in your shell's history:

```bash
.venv/bin/python -m homelab_ai hub add-node npu-node http://192.168.1.12:8801
.venv/bin/python -m homelab_ai hub add-node cpu-node https://cpu-node.ai.example.com --priority 50
.venv/bin/python -m homelab_ai hub nodes             # each node, and whether it answers
```

The hub picks new nodes up within `node_check_seconds`; no restart is needed. A node must allow the hub's address in
its `allowed_cidrs`.

| Command | |
|---|---|
| `hub add-node NAME URL [--priority N]` | Adds a node, or gives it a new address or key. The node with the lowest priority that has a model gets its requests; the next only when it is full (default 100) |
| `hub set-node NAME --disable` / `--enable` | Stops sending work to it, or starts again |
| `hub set-node NAME --priority N` | |
| `hub remove-node NAME` | |
| `hub nodes` | The nodes, and what each answers |

For `https://` addresses signed by your own CA, set `hub.ca_file` to the CA's certificate.

## App keys

They can also be made, changed and revoked in the [console](console.md).

```bash
.venv/bin/python -m homelab_ai app new notes                              # every local model
.venv/bin/python -m homelab_ai app new mail --model 'local/nomic-*' --rpm 60
.venv/bin/python -m homelab_ai app new nightly --batch --parallel 2
.venv/bin/python -m homelab_ai app new chat --model 'local/*' --model 'claude/*' --usd-per-month 20
.venv/bin/python -m homelab_ai app list
.venv/bin/python -m homelab_ai app revoke 1a2b3c4d
```

The key is shown once. Apps send it as `Authorization: Bearer hla_...`. A new key works, and a revoked one stops
working, within 5 seconds.

| Option | |
|---|---|
| `--model PATTERN` | Models it may use, such as `local/*`, `local/qwen3-*` or `claude/*`; repeat for more. None = every local model, and no vendor's |
| `--usd-per-day N`, `--usd-per-month N` | What it may spend on [vendors](vendors.md), by UTC day and month; more get `429` |
| `--rpm N` | Requests per minute; more get `429` |
| `--parallel N` | Requests at once; more get `429` |
| `--batch` | Its requests wait behind interactive ones |
| `--keep-bodies full` | Also keep its prompts and replies (`request_bodies`). The default, `none`, keeps only counts and times |

## Model names

| An app asks for | It runs on |
|---|---|
| `local/qwen3-1.7b` | any node that has it: what `/v1/models` lists |
| `qwen3-1.7b`, `qwen3:1.7b`, `Qwen3-1.7B` | the same, for apps that only know a model's own name |
| `npu-node/qwen3-1.7b` | that node only |
| `claude/claude-opus-5-6` | the vendor account `claude` ([vendors](vendors.md)); a vendor only ever by its name |

A model's name is its first alias on the node (Ollama's name without `:latest`, for Ollama's models), or else the last
part of its id. Nodes that have a model by the same name share its work, so give the same name only to the same model:
an embedding model must be the same on every node, or the vectors it makes won't match.

## The embedding guard

A name is no proof that two nodes run one model. When more than one node offers an embedding model under one name,
the hub embeds three fixed sentences on each and compares the vectors. Nodes whose vectors agree (cosine at least
0.95 for every sentence; 4-bit weights of the same model give about 0.98, another model about 0) share the name's
embedding requests. The others get none for `local/<name>` or `<name>`, but still answer when asked by node, as
`cpu-node/<name>`. Chat requests aren't guarded.

Which nodes are right: the largest group that agree; between groups of one size, the one with the node of the best
priority. A node is checked when the hub first sees the model, when the model changes (its size or date), and every
6 hours; a check that fails is tried again after 10 minutes. Until a node is checked it gets no embedding requests
under the shared name; until any is, the best node that is up serves alone.

`GET /hub/status` shows each check under `embedding_guard`, and `/v1/models` as `embedding_check`:

```json
"embedding_guard": {"nomic-embed-text": {"riscv-node": "reference", "cpu-node": "agrees"},
                    "embeddinggemma-2": {"riscv-node": "reference", "cpu-node": "differs (cosine 0.02)"}}
```

The hub logs a warning when a node differs. To compare more texts, such as a sample of the vectors an app has
stored, use `hub check-embeddings MODEL --texts FILE`.

## The queue

Each backend on each node takes as many requests at once as it says (an RK3588's NPU: 1; Ollama: its
`ollama_parallel`). A request goes to the node with the best (lowest) priority that has its model and a free place;
between nodes of one priority, to the least busy, then by name. So a fast node with a low priority takes the work,
and a slow one helps only when the fast one is full. Otherwise the request waits: interactive keys before batch keys, then first come, first served. A request that waits longer than
`queue_timeout_seconds` gets `429` with `Retry-After`. When a node can't be reached, or answers `429` or `503`, the
request goes to another node that has the model (three tries in all).

The queue is in the hub's memory: a restart of the hub ends the requests that are waiting. [Batches](batches.md)
are in the database, and carry on.

## Usage

Every request is a row in `requests`, partitioned by month:

| Column | |
|---|---|
| `started_at`, `app_key_id`, `app_name`, `client_ip` | when, and who |
| `endpoint`, `api` | `chat`, `completion` or `embedding`; `openai` or `ollama` |
| `model_requested`, `model`, `target_kind`, `target`, `target_model` | what was asked for, its public name, `node` or `vendor`, which one, and its own id |
| `status`, `error`, `finish_reason` | `499`: the app left before the reply was done |
| `prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens` | as the node or vendor counted them; prompt tokens include cached ones |
| `cache_write_tokens`, `cache_write_1h_tokens` | prompt tokens a vendor wrote to its cache (5 minutes; 1 hour) |
| `queue_ms`, `first_token_ms`, `total_ms`, `attempts` | time waiting for a node, to the first word, in all; tries |
| `cost_usd` | a vendor's reply, at the prices the hub knows ([vendors](vendors.md#prices)); empty for nodes |
| `batch_id` | the [batch](batches.md) it was part of |

```bash
.venv/bin/python -m homelab_ai hub usage --days 30
psql homelab_ai -c "SELECT target, count(*), avg(total_ms) FROM requests GROUP BY target"
```

The records are written by a thread of their own, so a slow database never holds up a reply; while the database is
away, they wait in memory.
