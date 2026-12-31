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

Apps don't call nodes: only the hub has a node's key. Apps use the hub's address with their own key (phase 4).

```bash
```

## Hub (port 8800)

| Address | Key | Answer |
|---|---|---|
| `GET /health` | no | `{"status": "ok", "role": "hub", "version": "0.1.0", "public_url": "https://ai.example.com"}` |

Every other address gets `401` until app keys arrive in phase 4.

## Coming

`/v1/*` on the hub, sending each request to a node or a vendor (phase 4); Ollama's `/api/*` on the hub; `/v1/files` and `/v1/batches` (phase 6). See the [plan](PLAN.md).
