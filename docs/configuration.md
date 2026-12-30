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
| `key_file` | `state/node_key.json` | Where the hash of the node's key is kept |
| `allowed_cidrs` | `127.0.0.1/32`, `::1/128` | Who may connect at all. Add your lab network, such as `192.168.1.0/24`, or use `install.sh --allow`. The key is checked as well |
| `trusted_proxies` | `127.0.0.1/32`, `::1/128` | Proxies whose `X-Forwarded-For` header is believed |

## `hub`

| Setting | Default | Meaning |
|---|---|---|
| `listen` | `0.0.0.0:8800` | Address and port |
| `public_url` | `https://ai.example.com` | The address apps use |
| `allowed_cidrs` | `127.0.0.1/32`, `::1/128` | Who may connect at all; add your lab network as for the node |
| `trusted_proxies` | `127.0.0.1/32`, `::1/128` | Proxies whose `X-Forwarded-For` header is believed, such as Caddy on the same machine |

Settings for models, the database, vendors and the queue come with later phases ([plan](PLAN.md)).
