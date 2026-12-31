# Development

## Layout

```
homelab_ai/
  __main__.py     python -m homelab_ai: setup, check, serve, node ..., hub ..., app ...
  config.py       config.yaml, its defaults and checks
  keys.py         making and checking keys
  security.py     the network and key checks, as ASGI middleware
  system.py       memory, CPUs, load, uptime
  node/app.py     a node's web service
  hub/app.py      the hub's web service
  hub/db.py       its PostgreSQL schema, app keys, nodes, vendor accounts, prices
  hub/registry.py the nodes: health, models, model names
  hub/queue.py    slots and the queue
  hub/forward.py  sending a request to a node, streaming it back, recording it
  hub/usage.py    writing usage records in a thread of their own
  hub/ollama.py   Ollama's API on the hub
  hub/guard.py    the embedding guard
  hub/prices.py   vendors' prices, and what a request cost
  hub/batches.py  /v1/files and /v1/batches, and the runner that sends batches' requests
  hub/console.py  the console's pages (hub/console_pages/: Jinja2 templates and CSS)
  hub/vendors/    Anthropic, Gemini, DeepSeek and Kimi, as nodes inside the hub
tests/            pytest; tests/hubkit.py has fake nodes and a throwaway PostgreSQL
install.sh        installs a role as systemd services
```

The servers are [Starlette](https://www.starlette.io/) apps run by uvicorn, and the hub calls out with httpx. All are
pure Python, so they install on `riscv64` without compiling. FastAPI is left out on purpose: its pydantic-core would
have to be built with Rust there.

## Tests

```bash
python3 -m venv .venv-dev
.venv-dev/bin/pip install -r requirements-dev.txt
.venv-dev/bin/ruff check .
.venv-dev/bin/pytest -q
```

The hub's tests need PostgreSQL's programs (`apt install postgresql`): they start a throwaway server of their own in a
temporary folder. Or point `HOMELAB_AI_TEST_DATABASE` at a server where they may make databases, such as
`postgresql://postgres@localhost/postgres`.

GitHub Actions runs the same on every push to `main` and on pull requests (`.github/workflows/ci.yml`).

## Running by hand

```bash
HOMELAB_AI_CONFIG=/tmp/test.yaml .venv/bin/python -m homelab_ai serve node
```

## License

Contributions are under the [Apache License 2.0](../LICENSE).
