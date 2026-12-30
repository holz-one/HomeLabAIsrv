# Development

## Layout

```
homelab_ai/
  __main__.py     python -m homelab_ai: setup, check, serve, node init|new-key|show
  config.py       config.yaml, its defaults and checks
  keys.py         making and checking keys
  security.py     the network and key checks, as ASGI middleware
  system.py       memory, CPUs, load, uptime
  node/app.py     a node's web service
  hub/app.py      the hub's web service
tests/            pytest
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

GitHub Actions runs the same on every push to `main` and on pull requests (`.github/workflows/ci.yml`).

## Running by hand

```bash
HOMELAB_AI_CONFIG=/tmp/test.yaml .venv/bin/python -m homelab_ai serve node
```

## License

Contributions are under the [Apache License 2.0](../LICENSE).
