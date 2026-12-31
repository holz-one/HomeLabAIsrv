"""
Finding .rkllm models on Hugging Face and downloading them to <models_dir>/rkllm: /node/hub/*, for the hub's console.
Like every node address, only the hub's key may use them. A Hugging Face token is only needed for private or gated
models; it is kept in hf_token next to the node's key (state/), or comes from HF_TOKEN.
"""

import os
import tempfile
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ..backends.rockchip import hub


def routes(models_dir: Path, token_file: Path) -> tuple[list, hub.Downloads]:
    def token():
        try:
            return token_file.read_text(encoding="utf-8").strip()
        except OSError:
            return os.environ.get("HF_TOKEN", "").strip()

    def save_token(value):
        if not value:
            token_file.unlink(missing_ok=True)
            return
        token_file.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=token_file.parent, prefix=".hf_token-")  # only readable by this user
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(value)
        os.replace(temporary, token_file)

    downloads = hub.Downloads(models_dir / "rkllm", lambda: None)

    def answer(f):
        async def view(request: Request):
            try:
                body = None
                if request.method in ("POST", "PUT"):
                    try:
                        body = await request.json()
                    except ValueError:
                        body = None
                    if not isinstance(body, dict):
                        raise hub.HubError("The request must be a JSON object", 400)
                result = await run_in_threadpool(f, request, body)
                return JSONResponse({"status": "success", **result})
            except hub.HubError as e:
                return JSONResponse({"status": "error", "error": str(e)}, e.status)
        return view

    def status(request, _body):
        current = token()
        return {"token": f"…{current[-4:]}" if current else None, "downloads": downloads.list()}

    def set_token(request, body):
        value = body.get("token")
        if not isinstance(value, str):
            raise hub.HubError("'token' must be a text", 400)
        value = value.strip()
        message = f"Token saved for {hub.whoami(value)}." if value else "Token removed."  # only one that works is saved
        save_token(value)
        return {"message": message}

    def search(request, _body):
        return {"models": hub.search(token(), request.query_params.get("q", ""))}

    def files(request, _body):
        repo = request.query_params.get("repo", "")
        found = hub.repo_files(token(), repo)["files"]

        def listing(suffix):
            return [{"name": f["name"], "size": f["size"], "wrong_chip": hub.wrong_chip(f"{repo}/{f['name']}")}
                    for f in found if f["name"].lower().endswith(suffix)]
        return {"models": listing(".rkllm"), "encoders": listing(".rknn")}

    def download(request, body):
        repo, file, encoder = body.get("repo"), body.get("file"), body.get("encoder")
        if not isinstance(repo, str) or not isinstance(file, str) or not isinstance(encoder, (str, type(None))):
            raise hub.HubError("'repo' and 'file' are required", 400)
        return {"download": downloads.start(token(), repo, file, encoder)}

    def cancel(request, _body):
        if not downloads.cancel(request.path_params["job_id"]):
            raise hub.HubError("There is no such download", 404)
        return {"message": "Cancelling."}

    return [
        Route("/node/hub", answer(status)),
        Route("/node/hub/token", answer(set_token), methods=["PUT"]),
        Route("/node/hub/search", answer(search)),
        Route("/node/hub/files", answer(files)),
        Route("/node/hub/downloads", answer(download), methods=["POST"]),
        Route("/node/hub/downloads/{job_id}", answer(cancel), methods=["DELETE"]),
    ], downloads
