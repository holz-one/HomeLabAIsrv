"""
The queue for requests that wait for a node. Each backend on each node takes as many requests at once as it says
(its slots: an RK3588's NPU takes 1). A request gets a free place on the node with the best priority that has its
model (among nodes of one priority, the least busy), and otherwise waits. Interactive requests go before batch ones,
and then first come, first served.

Requests of the hub's batches (batches.py) wait as batch requests, and don't count towards max_waiting: the batch
runner keeps their number down itself (batch_parallel).

The queue lives in the hub's memory: the app's connection waits with it. How long each request waited is kept with
its usage record.
"""

import asyncio
import itertools
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from .registry import Target

PRIORITY = {"interactive": 0, "batch": 1}


class NoTarget(Exception):
    """No node that is up has the model."""


class QueueTimeout(Exception):
    """The request waited too long, or too many wait already."""


@dataclass(order=True)
class _Waiter:
    rank: tuple[int, int]
    targets: Callable[[], list[Target]] = field(compare=False)
    future: asyncio.Future = field(compare=False)
    avoid: frozenset = field(compare=False, default=frozenset())
    counted: bool = field(compare=False, default=True)  # counts towards max_waiting


class Queue:
    def __init__(self, max_waiting: int = 100):
        self.max_waiting = max_waiting
        self.busy: dict[tuple[str, str], int] = defaultdict(int)
        self.waiting: list[_Waiter] = []
        self._count = itertools.count()

    def _pick(self, targets: list[Target], avoid: frozenset) -> Target | None:
        """The free place of the node with the best priority (the lowest number); between nodes of one priority, the
        least busy (as a share of its slots), then by name. A node of a worse priority gets a request only when
        every better one is full. Nodes in avoid are used only when no other node has the model."""
        pool = [t for t in targets if t.node not in avoid] or targets
        free = [t for t in pool if self.busy[t.slot_key] < t.slots]
        return min(free, key=lambda t: (t.priority, self.busy[t.slot_key] / t.slots, t.node), default=None)

    def dispatch(self):
        """Gives free places to waiting requests, in their order. Called whenever a place or a node changes."""
        for waiter in list(self.waiting):
            if waiter.future.done():
                self.waiting.remove(waiter)
                continue
            targets = waiter.targets()
            if not targets:
                self.waiting.remove(waiter)
                waiter.future.set_exception(NoTarget())
                continue
            target = self._pick(targets, waiter.avoid)
            if target is not None:
                self.busy[target.slot_key] += 1
                self.waiting.remove(waiter)
                waiter.future.set_result(target)

    async def acquire(self, targets: Callable[[], list[Target]], priority: str = "interactive", timeout: float = 120,
                      avoid: frozenset = frozenset(), counted: bool = True) -> Target:
        """
        A place to send the request to; call release() with it when the request is done.
        targets(): where the model can run now. avoid: nodes that already failed this request, used only as a last resort.
        counted: whether it counts towards max_waiting (not the requests of the hub's own batches).
        Raises NoTarget, or QueueTimeout.
        """
        future = asyncio.get_running_loop().create_future()
        waiter = _Waiter((PRIORITY.get(priority, 0), next(self._count)), targets, future, avoid, counted)
        if counted and self.counted_waiting() >= self.max_waiting:
            raise QueueTimeout(f"{self.counted_waiting()} requests are waiting already")
        self.waiting.append(waiter)
        self.waiting.sort()
        self.dispatch()
        try:
            await asyncio.wait({future}, timeout=timeout)
        except asyncio.CancelledError:  # the app left while waiting
            self._give_up(waiter)
            raise
        if not future.done():
            self._give_up(waiter)
            raise QueueTimeout(f"no node was free within {timeout:g} seconds")
        return future.result()

    def counted_waiting(self) -> int:
        return sum(1 for w in self.waiting if w.counted)

    def _give_up(self, waiter: _Waiter):
        if waiter in self.waiting:
            self.waiting.remove(waiter)
        if waiter.future.done() and not waiter.future.cancelled() and waiter.future.exception() is None:
            self.release(waiter.future.result())  # it got a place just as it left
        else:
            waiter.future.cancel()

    def release(self, target: Target):
        self.busy[target.slot_key] = max(0, self.busy[target.slot_key] - 1)
        self.dispatch()

    def stats(self) -> dict:
        return {"waiting": len(self.waiting), "busy": {f"{n}/{b}": c for (n, b), c in self.busy.items() if c}}
