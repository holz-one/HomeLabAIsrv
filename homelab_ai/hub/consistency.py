"""
Whether the nodes that have an embedding model by the same name make the same vectors.

The hub shares a model's work among every node that has it by that name. For a chat model, a slightly different build
only words a reply differently; for an embedding model it matters more: vectors stored from one node are searched with
vectors from another, so the two must agree. Builds differ (Ollama's GGUF and an ONNX export, other quantizations),
so this measures it, on texts of your own:

  cosine      of the two vectors for the same text: 1.0 is the same direction
  neighbours  of each text among the others, the k nearest by each node: the share that is the same. This is what a
              search sees: a vector a little off still finds the same texts
  reference   the same, against vectors stored before (from an app's database), when they are given

  python -m homelab_ai hub check-embeddings nomic-embed-text --texts sample.jsonl [--prefix "search_document: "]

sample.jsonl: one {"text": "..."} per line, or {"text": "...", "embedding": [...]} with a stored vector; or a .txt
file with one text per line.
"""

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

SAME, CLOSE = 0.999, 0.99            # cosine: the same model; close enough to search each other's vectors
SAME_NEIGHBOURS, CLOSE_NEIGHBOURS = 0.95, 0.85


def read_texts(path: Path, limit: int | None = None) -> tuple[list[str], list[list[float]] | None]:
    texts, stored = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if path.suffix == ".jsonl":
            row = json.loads(line)
            texts.append(row["text"])
            stored.append(row.get("embedding"))
        else:
            texts.append(line)
        if limit and len(texts) >= limit:
            break
    if not texts:
        raise ValueError(f"{path} has no texts")
    return texts, stored if stored and all(v for v in stored) else None


def _normalised(vectors: list[list[float]]):
    try:
        import numpy as np
    except ImportError:
        out = []
        for v in vectors:
            length = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / length for x in v])
        return out
    m = np.asarray(vectors, dtype=np.float64)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def cosines(a: list[list[float]], b: list[list[float]]) -> list[float]:
    """The cosine of each pair a[i], b[i]."""
    na, nb = _normalised(a), _normalised(b)
    try:
        import numpy as np
        return [float(x) for x in np.sum(na * nb, axis=1)]
    except ImportError:
        return [sum(x * y for x, y in zip(u, v)) for u, v in zip(na, nb)]


def neighbours(vectors: list[list[float]], k: int) -> list[set[int]]:
    """For each vector, the k nearest of the others (by cosine)."""
    m = _normalised(vectors)
    k = min(k, len(vectors) - 1)
    try:
        import numpy as np
        scores = m @ m.T
        np.fill_diagonal(scores, -np.inf)
        return [set(np.argpartition(-row, k)[:k].tolist()) for row in scores]
    except ImportError:
        out = []
        for i, u in enumerate(m):
            scores = sorted(((sum(x * y for x, y in zip(u, v)), j) for j, v in enumerate(m) if j != i), reverse=True)
            out.append({j for _, j in scores[:k]})
        return out


def agreement(a: list[list[float]], b: list[list[float]], k: int = 10) -> dict[str, Any]:
    """How alike two sets of vectors for the same texts are."""
    if len(a) != len(b):
        raise ValueError("Both need a vector for every text")
    if len(a[0]) != len(b[0]):
        return {"dimensions": [len(a[0]), len(b[0])], "verdict": "different", "why": "the vectors have different lengths"}
    cos = cosines(a, b)
    near_a, near_b = neighbours(a, k), neighbours(b, k)
    shared = [len(x & y) / max(1, len(x)) for x, y in zip(near_a, near_b)]
    ordered = sorted(cos)
    result = {
        "texts": len(a), "dimensions": len(a[0]), "k": min(k, len(a) - 1),
        "cosine_mean": statistics.fmean(cos), "cosine_min": ordered[0], "cosine_p1": ordered[max(0, len(ordered) // 100 - 1)],
        "neighbours_shared": statistics.fmean(shared), "neighbours_shared_min": min(shared),
    }
    if result["cosine_min"] >= SAME and result["neighbours_shared"] >= SAME_NEIGHBOURS:
        result["verdict"], result["why"] = "same", "the same vectors, to rounding"
    elif result["cosine_mean"] >= CLOSE and result["neighbours_shared"] >= CLOSE_NEIGHBOURS:
        result["verdict"], result["why"] = "close", "near enough that searches find the same texts"
    else:
        result["verdict"], result["why"] = "different", "searches would find other texts: don't mix their vectors"
    return result


def embed_on(client, node: dict[str, Any], node_model: str, texts: list[str], batch: int = 16) -> tuple[list[list[float]], float]:
    """Vectors from one node, asked directly (not through the queue), and the seconds per text."""
    vectors: list[list[float]] = []
    started = time.perf_counter()
    for i in range(0, len(texts), batch):
        r = client.post(f"{node['url']}/v1/embeddings", headers={"Authorization": f"Bearer {node['key']}"},
                        json={"model": node_model, "input": texts[i:i + batch]}, timeout=600)
        if r.status_code != 200:
            raise RuntimeError(f"{node['name']} answered {r.status_code}: {r.text[:200]}")
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        vectors += [d["embedding"] for d in data]
    return vectors, (time.perf_counter() - started) / len(texts)
