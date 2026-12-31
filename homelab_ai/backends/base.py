"""What every AI backend provides."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any


class BadRequest(ValueError):
    """A request that can't be answered as it is. code: OpenAI's name for the problem, if it has one."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code if isinstance(code, str) else None


class QueueFull(RuntimeError):
    """Too many requests are waiting already."""


class Reply:
    """
    A generator with what to close after it. A generator that was never started doesn't run its own cleanup when it is
    closed, and a client can leave that early.
    """

    def __init__(self, generator, source):
        self._generator, self._source = generator, source

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._generator)

    def close(self):
        self._generator.close()
        self._source.close()

    __del__ = close


class ModelBackend:
    name = ""
    label = ""
    folder: str | None = None  # models live in <node.models_dir>/<folder>

    def __init__(self, config: dict[str, Any]):
        self.config = config

    @property
    def location(self) -> str:
        """Where the models come from: a folder, or a web address."""
        return str(Path(self.config["storage"]["models_dir"]) / self.folder)

    @property
    def slots(self) -> int:
        """How many requests this backend runs at once; the hub sends no more than that. Others wait in its queue."""
        return 1

    def unavailable_reason(self) -> str | None:
        """Why this backend cannot run models right now, or None when it can."""
        raise NotImplementedError

    def list_models(self) -> list[dict[str, Any]]:
        """Models as {id, variant_name, directory_path, model_type, disk_size_mb}."""
        return []

    def chat(self, model: dict[str, Any], messages: list[dict[str, str]], options: dict[str, Any],
             usage: dict[str, Any]) -> Iterator[str | tuple[str, Any]]:
        """
        Loads the model, then returns an iterator over the reply: texts, or ("content", text), ("reasoning", text)
        and ("tool", a tool call in OpenAI's format).

        options: max_tokens, temperature, repetition_penalty, context_length, and in "request" the whole request in
        OpenAI's format, for backends that can do more with it.
        usage: filled in with prompt_tokens, completion_tokens and maybe finish_reason by the time the iterator ends.
        Raises BadRequest for messages the model can't answer, RuntimeError if the model cannot be loaded.
        """
        raise NotImplementedError

    def complete(self, model: dict[str, Any], prompt: str, options: dict[str, Any],
                 usage: dict[str, Any]) -> Iterator[str | tuple[str, Any]]:
        """Like chat, but continues a text as it is, without the model's chat format."""
        raise BadRequest(f"{self.label} can only chat here, not continue a text")

    def load(self, model: dict[str, Any]):
        """Loads a model ahead of its first request, where that is possible."""

    def embed(self, model: dict[str, Any], texts: list[str], usage: dict[str, int]) -> list[list[float]]:
        """
        Returns a vector for each text. Texts longer than the context length are cut.

        usage: filled in with prompt_tokens.
        Raises ValueError if the model does not make embeddings, RuntimeError if it cannot be run.
        """
        raise RuntimeError(f"{self.label} can't make embeddings here")

    def loaded_models(self) -> list[str]:
        return []

    def unload_all(self) -> int:
        """Frees the memory models are using. Returns how many were unloaded."""
        return 0
