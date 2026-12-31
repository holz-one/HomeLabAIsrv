"""
The embedding guard: models with the same name on different nodes are pooled for embeddings only if they make the
same vectors.

A name is no proof: two nodes can call different models by one name, or run one model with different weights, and
an app that stores vectors from one and searches with the other finds the wrong texts. So when two or more nodes
offer an embedding model under one name, the hub embeds a few fixed sentences on each, and compares.

Who is right: the largest group of nodes that agree with each other; between groups of one size, the group of the
node with the best priority (then the first name). Nodes outside it, and nodes not checked yet, get no embedding
requests under the shared name; they can still be asked by name, as <node>/<name>. Until any node of the name is
checked, the best node that is up serves alone.
"""

import math
from dataclasses import dataclass
from typing import Any

# Short and plain, so that a slow node checks them in seconds
PROBES = [
    "The cat sat on the warm windowsill.",
    "Interest rates rose for the third month in a row.",
    "Photosynthesis turns sunlight into chemical energy.",
]
AGREE = 0.95        # the lowest cosine of a probe's two vectors for two nodes to agree; 4-bit weights give ~0.98
RECHECK = 6 * 3600  # seconds before a model is checked again
RETRY = 600         # seconds before a check that failed is tried again


def fingerprint(model: dict[str, Any]) -> tuple:
    """What changes when a node's model is replaced under the same id."""
    return model["id"], model.get("size_mb"), model.get("created")


@dataclass
class Check:
    fingerprint: tuple
    at: float
    vectors: list[list[float]] | None = None
    error: str | None = None

    def due(self, now: float) -> bool:
        return now - self.at > (RECHECK if self.vectors is not None else RETRY)


def _unit(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def similarity(a: list[list[float]], b: list[list[float]]) -> float:
    """The lowest cosine between the two nodes' vectors of the same probe; -1 when their sizes differ."""
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return -1.0
    return min(sum(p * q for p, q in zip(_unit(x), _unit(y))) for x, y in zip(a, b))


def verdicts(members: list[tuple[str, Check | None]]) -> dict[str, str]:
    """
    members: (node, its check) for each node that has the model, best first (by priority, then name).
    Returns node -> "reference", "agrees", "differs (cosine 0.02)", "checking" or "check failed: ...".
    """
    checked = [(node, c.vectors) for node, c in members if c is not None and c.vectors is not None]
    groups = [[n for n, v in checked if similarity(vectors, v) >= AGREE] for _, vectors in checked]
    best = max(groups, key=len, default=[])  # max keeps the first of equal size: the best node's
    reference = best[0] if best else None
    reference_vectors = dict(checked).get(reference)
    out = {}
    for node, check in members:
        if check is None or (check.vectors is None and check.error is None):
            out[node] = "checking"
        elif check.vectors is None:
            out[node] = f"check failed: {check.error}"
        elif node == reference:
            out[node] = "reference"
        elif node in best:
            out[node] = "agrees"
        else:
            out[node] = f"differs (cosine {similarity(reference_vectors, check.vectors):.2f})"
    return out


def pooled(verdict: str) -> bool:
    return verdict in ("reference", "agrees")

