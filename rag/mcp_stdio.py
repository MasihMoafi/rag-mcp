"""Serial tool execution with a separate reader for stdio control messages."""
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event, Lock
from typing import Any
import io
import json
import os
import sys


@contextmanager
def protocol_writer() -> Generator[Callable[[dict[str, Any], bool], None], None, None]:
    """Keep a private copy of the protocol descriptor while tools silence fd 1."""
    stream = sys.stdout
    try:
        shared_descriptor = stream.fileno() in (1, 2)
    except io.UnsupportedOperation:
        shared_descriptor = False
    wire = os.fdopen(os.dup(stream.fileno()), 'w', encoding='utf-8', newline='') if shared_descriptor else stream
    lock = Lock()

    def write(message: dict[str, Any], content_length: bool) -> None:
        payload = json.dumps(message, separators=(',', ':'))
        with lock:
            if content_length:
                data = payload.encode('utf-8')
                wire.buffer.write(f'Content-Length: {len(data)}\r\n\r\n'.encode('ascii') + data)
            else:
                wire.write(payload + '\n')
            wire.flush()
    try:
        yield write
    finally:
        if shared_descriptor:
            wire.close()


class RequestQueue:
    """One worker protects process-wide retrieval caches, settings and output suppression."""

    def __init__(self, worker: ThreadPoolExecutor) -> None:
        self.executor = worker
        self.lock = Lock()
        self.pending: dict[int | str, tuple[Future[None], Event]] = {}

    def submit(self, request_id: int | str, run: Callable[[Event], None]) -> None:
        event = Event()
        with self.lock:
            future = self.executor.submit(run, event)
            self.pending[request_id] = (future, event)

        def finished(done: Future[None]) -> None:
            with self.lock:
                current = self.pending.get(request_id)
                if current is not None and current[0] is done:
                    del self.pending[request_id]

        future.add_done_callback(finished)

    def cancel(self, request_id: int | str) -> None:
        with self.lock:
            pending = self.pending.get(request_id)
            if pending is not None:
                pending[1].set()
        if pending is not None:
            pending[0].cancel()

    def finish(self, request_id: int | str | None) -> bool:
        """Claim the reply before writing it, or discard it if cancellation came first."""
        with self.lock:
            pending = self.pending.pop(request_id, None) if request_id is not None else None
            return pending is None or not pending[1].is_set()
