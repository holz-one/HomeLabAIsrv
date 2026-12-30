# API

Errors come in OpenAI's form: `{"error": {"message": "...", "type": "...", "code": null}}`.

## Node (port 8801)

| Address | Key | Answer |
|---|---|---|
| `GET /health` | no | `{"status": "ok", "role": "node", "name": "npu-node", "version": "0.1.0", "key_set": true}` |
| `GET /v1/models` | yes | OpenAI's model list. Empty until the backends arrive in phase 3 |
| `GET /node/status` | yes | Name, version, key id, backends, loaded models, machine, CPUs, load, memory, uptime |

```bash
curl http://192.168.1.12:8801/health
curl -H "Authorization: Bearer hln_..." http://192.168.1.12:8801/node/status
```

## Hub (port 8800)

| Address | Key | Answer |
|---|---|---|
| `GET /health` | no | `{"status": "ok", "role": "hub", "version": "0.1.0", "public_url": "https://ai.example.com"}` |

Every other address gets `401` until app keys arrive in phase 4.

## Coming

`/v1/chat/completions`, `/v1/completions` and `/v1/embeddings` on nodes (phase 3) and the hub (phase 4); Ollama's
`/api/*` on the hub; `/v1/files` and `/v1/batches` (phase 6). See the [plan](PLAN.md).
