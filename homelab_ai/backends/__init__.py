"""The node's model runtimes, one module each. `node.ai.backends` in config.yaml picks which are used."""

import logging
import platform
import shutil
from pathlib import Path
from typing import Any

from .base import BadRequest, ModelBackend, QueueFull, Reply
from .huggingface import HuggingFaceBackend
from .ollama import OllamaBackend
from .rkllm import RkllmBackend
from .rv2 import Rv2Backend

logger = logging.getLogger("homelab_ai.node")

BACKENDS = {b.name: b for b in (Rv2Backend, RkllmBackend, HuggingFaceBackend, OllamaBackend)}

# Used when node.ai.backends is "auto". Ollama is added wherever it is installed or set up.
BACKENDS_BY_MACHINE = {
    "riscv64": ["rv2"],                     # Orange Pi RV2 (SpacemiT K1)
    "x86_64": ["huggingface"],
}


def is_rockchip() -> bool:
    """Whether this is a Rockchip board, such as the Orange Pi 5 Plus (RK3588), which has an NPU for rkllm."""
    try:
        return b"rockchip" in Path("/proc/device-tree/compatible").read_bytes()
    except OSError:
        return False


def backend_names(config: dict[str, Any]) -> list[str]:
    """Names of the backends to use on this machine."""
    ai = config.get("ai") or {}
    wanted = ai.get("backends") or "auto"
    if wanted == "auto":
        names = list(BACKENDS_BY_MACHINE.get(platform.machine(), []))
        if platform.machine() == "aarch64" and is_rockchip():
            names.append("rkllm")
        if ai.get("ollama_url") or shutil.which("ollama"):
            names.append("ollama")
        return names
    if isinstance(wanted, str):
        wanted = [wanted]
    for name in wanted:
        if name not in BACKENDS:
            logger.warning(f"Unknown AI backend '{name}' in node.ai.backends; choose from {', '.join(BACKENDS)}")
    return [name for name in wanted if name in BACKENDS]


__all__ = ["BACKENDS", "BadRequest", "ModelBackend", "QueueFull", "Reply", "backend_names"]
