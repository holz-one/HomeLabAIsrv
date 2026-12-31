# The console

A web page on the hub, at `/console`, for whoever looks after it. It has six pages:

- **Overview:** requests, tokens and spending today and this month; a chart of each for the last 30 days; the nodes,
  and the queue.
- **Usage:** requests, tokens, times and cost by app and model, and by node and vendor, for 1 to 365 days; the
  latest failures.
- **Nodes and vendors:** whether each answers, and its models. Set a node's priority and a vendor account's
  requests at once; disable or enable either.
- **App keys:** make one (shown once), change its models, limits and spending caps, or revoke it; what each spent
  today and this month.
- **Prices:** the price table; add a price for a model.
- **Batches:** every app's batches; cancel one.

There is also a log of every change made in the console and who made it, and the list of admin keys.

## Signing in

The console takes an **admin key**, made on the hub's machine and shown once:

```bash
cd /srv/HomeLabAIsrv
.venv/bin/python -m homelab_ai hub new-admin-key sam       # hladm_..., shown once
.venv/bin/python -m homelab_ai hub admin-keys              # who has one, and when they last signed in
.venv/bin/python -m homelab_ai hub revoke-admin-key 1a2b3c4d
```

Open `https://ai.example.com/console` (or `http://<hub>:8800/console`) and paste the key.

- **The browser gets a session, not the key.** The session lasts 12 hours, and signing out or revoking the admin
  key ends it at once.
- **Sessions survive a restart.** They are kept in the database, so a restart of the hub doesn't sign anyone out.
- **Failed sign-ins are slowed down.** After 10 wrong keys from one address within 5 minutes, that address waits.
- **An app key doesn't open the console, and an admin key doesn't work as an app key.**

The console answers only the networks in `allowed_cidrs`, like the rest of the hub.

## What it doesn't do

- **No node or vendor keys.** Adding a node or a vendor account, or giving one a new key, stays in a terminal
  (`hub add-node`, `scripts/add-vendor.sh`), so those keys never pass through a browser.
- **Some settings stay in the terminal:** peak hours and prices for long prompts (`hub set-price`), and the
  embedding check (`hub check-embeddings`).

## Over plain HTTP

Over `http://`, the admin key you type, the session cookie and a new app key shown on the page cross the network
unencrypted. On a lab network of your own that may be fine. Otherwise use the hub's HTTPS address through a proxy
such as Caddy. The cookie is then marked `Secure`, when the proxy is in `trusted_proxies` and sends
`X-Forwarded-Proto: https`.

## How it is protected

- **The cookie:** `HttpOnly`, `SameSite=Strict`, and only for `/console`. The database keeps only a hash of it.
- **Forms:** each carries a token tied to the session, and the browser's `Origin` must be the console's own.
- **The pages:** they load nothing from elsewhere and run no JavaScript. They send a strict
  `Content-Security-Policy` and can't be put in a frame. Browsers don't cache them (`Cache-Control: no-store`).
- **The log:** every change goes to `console_log`, with who made it and from which address. A new app key isn't
  written there, only its id and limits.
