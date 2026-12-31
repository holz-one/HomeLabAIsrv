# Configuration

Settings are in `config.yaml` in the repo folder; git ignores it. The installer makes it from
[`config.example.yaml`](../config.example.yaml). Anything left out takes the default below.
Set `HOMELAB_AI_CONFIG` to use another file.

Restart the service after a change. Check a file with:

```bash
.venv/bin/python -m homelab_ai check
```

Relative paths are relative to the repo folder.

## `role`

`node`, `hub` or `both`. Set by `install.sh --role`.

## `node`

| Setting | Default | Meaning |
|---|---|---|
| `name` | the host name | The node's name, as in `<name>.ai.example.com` |
| `listen` | `0.0.0.0:8801` | Address and port. `[::]:8801` for IPv6 |
| `key_file` | `state/node_key.json` | Where the hash of the node's key is kept. A Hugging Face token for downloads is kept next to it, in `hf_token` |
| `models_dir` | `models` | Where the models are, one folder per backend: `rv2/<org>/<model>/` (ONNX) and `rkllm/<model>/*.rkllm`. Set by `install.sh --models-dir` |
| `allowed_cidrs` | `127.0.0.1/32`, `::1/128` | Who may connect at all. Add your lab network, such as `192.168.1.0/24`, or use `install.sh --allow`. The key is checked as well |
| `trusted_proxies` | `127.0.0.1/32`, `::1/128` | Proxies whose `X-Forwarded-For` header is believed |
| `ai` | | The models; below |

### `node.ai`

| Setting | Default | Meaning |
|---|---|---|
| `backends` | `auto` | Which backends run. `auto`: `rkllm` on a Rockchip board, `rv2` on `riscv64`, `huggingface` on `x86_64`, and `ollama` wherever Ollama is installed or `ollama_url` is set. Or a list, such as `[rkllm, ollama]` |
| `ollama_url` | empty | Ollama's address; empty means `http://127.0.0.1:11434` |
| `ollama_parallel` | `1` | Requests Ollama runs at once. Keep it the same as Ollama's `OLLAMA_NUM_PARALLEL`; the hub reads it as the node's slots |
| `ollama_num_ctx` | `0` | Context length for Ollama's models; `0` keeps Ollama's own |
| `default_context_length` | `2048` | Context length of `rv2` and `rkllm` models that don't say |
| `default_max_tokens` | `256` | Longest reply, when a request doesn't say |
| `default_temperature` | `0.7` | When a request doesn't say |
| `repetition_penalty` | `1.1` | |
| `thinking` | `false` | `rkllm`: whether models that can switch thinking on think, when a request doesn't say |
| `max_queue` | `3` | `rkllm`: requests that may wait or run; more get `429` |
| `idle_unload_seconds` | `900` | `rkllm`: frees the NPU after a model is this long unused; `0` keeps it loaded |
| `rkllm_library`, `rknn_library` | `/usr/lib/librkllmrt.so`, `/usr/lib/librknnrt.so` | Rockchip's runtimes (rkllm 1.3, and rknn for images) |

## `hub`

| Setting | Default | Meaning |
|---|---|---|
| `listen` | `0.0.0.0:8800` | Address and port |
| `public_url` | `https://ai.example.com` | The address apps use |
| `allowed_cidrs` | `127.0.0.1/32`, `::1/128` | Who may connect at all; add your lab network as for the node |
| `trusted_proxies` | `127.0.0.1/32`, `::1/128` | Proxies whose `X-Forwarded-For` header is believed, such as Caddy on the same machine |
| `database` | `postgresql:///homelab_ai` | PostgreSQL. The default is on this machine, over its socket as the service's user; the installer makes it |
| `master_key_file` | `/etc/homelab-ai/hub_master.key` | Encrypts the nodes' keys in the database. Kept outside the repo; `install.sh` makes it (root, readable by the service's group). Keep a copy |
| `ca_file` | empty | CA certificate for nodes at `https://` addresses, such as your lab's own CA; empty = the system's |
| `node_check_seconds` | `10` | How often the hub asks each node how it is and which models it has |
| `queue_timeout_seconds` | `120` | A request that waits longer than this for a free node gets `429` |
| `max_waiting` | `100` | Requests that may wait at once; more get `429` at once |
| `batch_parallel` | `8` | Batch requests on their way at once, across all batches ([batches](batches.md)) |
| `batch_window` | empty | When batches run, such as `22:00-07:00` in the hub machine's time; empty = any time |
| `batch_keep_days` | `30` | Days a batch's output and error files are kept |
| `max_file_mb` | `100` | The largest file an app may upload to `/v1/files` |

See [the hub](hub.md). Vendor accounts and prices are in the database, not here: see [vendors](vendors.md).
