"""
Sends a model's blocking reply to an async web response.

The backends write in threads, a word at a time. When the client goes away, the model has to be told, or the NPU
keeps writing for nobody: `left` is the engine's `cancelled`, so a reply that is being written stops after its next
word, and one that is waiting between words is closed at once.
"""

import threading
from collections.abc import AsyncIterator, Iterator

from starlette.concurrency import run_in_threadpool

_END = object()


class Relay:
    def __init__(self, left: threading.Event):
        self.left, self.reply = left, None
        self._lock, self._busy = threading.Lock(), False

    def _next(self):
        with self._lock:
            if self.left.is_set():
                return _END
            self._busy = True
        try:
            return next(self.reply, _END)
        finally:
            with self._lock:
                self._busy = False
                gone = self.left.is_set()
            if gone:
                self.reply.close()

    def _leave(self):
        with self._lock:
            self.left.set()
            idle = not self._busy  # else _next closes it when the word it waits for comes
        if idle and self.reply is not None:
            self.reply.close()

    async def stream(self, reply: Iterator[str]) -> AsyncIterator[str]:
        self.reply = reply
        finished = False
        try:
            while True:
                chunk = await run_in_threadpool(self._next)
                if chunk is _END:
                    finished = True
                    return
                yield chunk
        finally:
            if finished:
                reply.close()
            else:
                # The client left. Closing can wait for the model to stop, so not in the event loop.
                threading.Thread(target=self._leave, daemon=True).start()
