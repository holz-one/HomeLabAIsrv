# API

Errors come in OpenAI's form: `{"error": {"message": "...", "type": "...", "code": null}}`.

## Node (port 8801)

| Address | Key | Answer |
|---|---|---|
| `GET /health` | no | `{"status": "ok", "role": "node", "name": "npu-node", "version": "0.1.0", "key_set": true}` |
| `GET /v1/models` | yes | OpenAI's model list, with each model's `backend`, `status`, `context_length`, `capabilities` (`completion`, `embedding`, `vision`, `tools`, `thinking`) and `aliases` |
| `POST /v1/chat/completions` | yes | OpenAI's chat, with `stream`, tools, images (base64 data URLs), `response_format`, `reasoning_effort` |
| `POST /v1/completions` | yes | Text completion of a `prompt` |
| `POST /v1/embeddings` | yes | Vectors of a text or a list; `dimensions` shortens them, `encoding_format: base64` packs them |
| `GET /node/status` | yes | Name, version, key id, backends (with `slots`: requests each runs at once), loaded models, total `slots`, machine, CPUs, load, memory, uptime |
| `POST /node/load` | yes | `{"model": "..."}` loads a model ahead of use |
| `POST /node/unload` | yes | Unloads every model, freeing the NPU and memory |
| `/node/hub/*` | yes | Finds `.rkllm` models on Hugging Face and downloads them (for the hub's console, phase 7) |

A model can be named by its id (`Qwen3-1.7B`, `ollama/qwen3:1.7b`), Ollama's name (`qwen3:1.7b`) or an alias
(`qwen3-1.7b`). A model that can't do what is asked gets `404` (an embedding model asked to chat) or `400` (a model
without eyes sent an image). A busy NPU answers `429`; a backend that fails answers `503`. A client that leaves during a
streamed reply stops the model.

```bash
curl http://192.168.1.12:8801/health
curl -H "Authorization: Bearer hln_..." http://192.168.1.12:8801/node/status
curl -H "Authorization: Bearer hln_..." http://192.168.1.12:8801/v1/chat/completions \
     -d '{"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
curl -H "Authorization: Bearer hln_..." http://192.168.1.12:8801/v1/embeddings \
     -d '{"model": "nomic-embed-text", "input": ["first text", "second text"]}'
```

Apps don't call nodes: only the hub has a node's key. Apps use the hub's address with their own key.

## Hub (port 8800)

| Address | Key | Answer |
|---|---|---|
| `GET /health` | no | `{"status": "ok", "role": "hub", "version": "0.1.0", "public_url": "...", "database": "ok", "nodes_up": 3, "nodes": 3, "waiting": 0}`; `status` is `degraded` while the database is away |
| `GET /v1/models` | app | The models of the nodes that are up, as `local/<name>`, with `nodes`, `capabilities`, `context_length` and, when nodes share an embedding model, `embedding_check`; only those the key may use |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings` | app | As on a node; the hub picks the node. `model` in the reply is the public name. The header `X-Served-By` names the node |
| `POST /v1/files` (multipart: `purpose=batch`, `file`); `GET /v1/files`, `/v1/files/{id}`, `/v1/files/{id}/content`; `DELETE /v1/files/{id}` | app | The key's own files, for [batches](batches.md), as OpenAI's Files API |
| `POST /v1/batches`; `GET /v1/batches`, `/v1/batches/{id}`; `POST /v1/batches/{id}/cancel` | app | The key's own [batches](batches.md), as OpenAI's Batch API |
| `/console` | admin key, then a session cookie | The [console](console.md): web pages, not an API |
| `GET /hub/status` | app | Each node (up or not, its models and slots), the queue, the batch runner, the [embedding guard](hub.md#the-embedding-guard)'s checks, and the database |
| `POST /api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/show`; `GET /api/tags`, `/api/ps`, `/api/version` | app | Ollama's API, for apps written for Ollama. Streams NDJSON as Ollama does |

Model names, the queue and usage records: see [the hub](hub.md).

| Status | When |
|---|---|
| `401` | no app key, or one that is revoked |
| `403` | the key may not use that model (`model_not_allowed`), or the address isn't allowed |
| `404` | no node has the model (`model_not_found`) |
| `429` | over the key's limits, or every node with the model stayed busy for `queue_timeout_seconds` (with `Retry-After`) |
| `503` | no node that has the model is up (`no_node`), or it couldn't be reached |

```bash
curl -H "Authorization: Bearer hla_..." https://ai.example.com/v1/models
curl -H "Authorization: Bearer hla_..." https://ai.example.com/v1/embeddings \
     -d '{"model": "local/nomic-embed-text", "input": "a text"}'
curl -H "Authorization: Bearer hla_..." https://ai.example.com/api/chat \
     -d '{"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "Hello"}]}'
```

OpenAI's libraries work with `base_url="https://ai.example.com/v1"` and the app key as `api_key`; Ollama's with
`host="https://ai.example.com"` and the key in an `Authorization` header.

## Coming

Moving DuckLakeHouse and the apps to the hub in phase 8. See the [plan](PLAN.md).
