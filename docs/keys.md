# Keys and access

Every request is checked twice:

1. **Network.** The caller's address must be in `allowed_cidrs`; otherwise `403`. The address comes from
   `X-Forwarded-For` only when the connection is from one of `trusted_proxies`.
2. **Key.** Every address except `/health` needs `Authorization: Bearer <key>`; otherwise `401`.

WebSocket connections are refused.

## Kinds of keys

| Key | Looks like | Made by | Used by |
|---|---|---|---|
| Node key | `hln_<id>_<secret>` | the node | the hub, to call that node |
| App key | `hla_<id>_<secret>` | the hub: `python -m homelab_ai app new` ([the hub](hub.md#app-keys)), or the console | an app, to call the hub |
| Admin key | `hladm_<id>_<secret>` | the hub: `python -m homelab_ai hub new-admin-key NAME` | a person, to sign in to the [console](console.md), with a code from an authenticator app |
| Vendor key | the vendor's own | you: `hub add-vendor` ([vendors](vendors.md)) | the hub, to call Claude, Gemini, DeepSeek or Kimi |

The `<id>` names a key in logs and lists without giving it away. A key is shown once, when it is made. Only a SHA-256
hash of it is kept: the keys are long and random, so a slow password hash would add nothing.

## A node's key

```bash
.venv/bin/python -m homelab_ai node init      # make a key if the node has none (the installer does this)
.venv/bin/python -m homelab_ai node show      # which key it has: id and date, not the key
.venv/bin/python -m homelab_ai node new-key   # replace it
```

The hash is in `state/node_key.json`, readable only by the service's user. A new key works at once, without a restart,
and the old one stops working. Until a node has a key, it lets no one past `/health`.

Give the key to the hub when you add the node there ([adding nodes](hub.md#adding-nodes)). The hub keeps it
encrypted in its database, with a master key that only the hub has.

```bash
curl -H "Authorization: Bearer hln_..." http://192.168.1.12:8801/node/status
```
