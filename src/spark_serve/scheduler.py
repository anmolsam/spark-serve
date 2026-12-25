"""An admission controller for the threaded HTTP server."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum

from .config import check_int, check_number


class Priority(str, Enum):
    INTERACTIVE = "interactive"
    COMPACTION = "compaction"
    BATCH = "batch"

    @classmethod
    def parse(cls, name: str) -> Priority:
        if name == "summary":
            return cls.COMPACTION
        try:
            return cls(name)
        except ValueError as exc:
            raise ValueError(
                "priority must be interactive, compaction, summary or batch"
            ) from exc


class QueueFull(Exception):
    pass


class QueueTimeout(Exception):
    pass


@dataclass(eq=False)
class _Waiter:
    priority: Priority
    arrived: float
    ready: threading.Event
    admitted: bool = False


class PriorityScheduler:
    def __init__(
        self,
        max_in_flight: int,
        max_queue: int,
        queue_timeout_s: float,
        aging_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        check_int("max_in_flight", max_in_flight)
        check_int("max_queue", max_queue, 0)
        check_number("queue_timeout_s", queue_timeout_s)
        check_number("aging_s", aging_s)
        self._capacity = max_in_flight
        self._limit = max_queue
        self._timeout = queue_timeout_s
        self._aging = aging_s
        self._clock = clock
        self._lock = threading.Lock()
        self._active = 0
        self._waiting: list[_Waiter] = []

    @property
    def queued(self) -> int:
        with self._lock:
            return len(self._waiting)

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    def _expire(self, now: float) -> None:
        while self._waiting and now - self._waiting[0].arrived >= self._timeout:
            self._waiting.pop(0).ready.set()

    def _acquire(self, priority: Priority) -> None:
        with self._lock:
            now = self._clock()
            if self._active < self._capacity:
                self._active += 1
                return
            self._expire(now)
            if len(self._waiting) >= self._limit:
                raise QueueFull
            waiter = _Waiter(priority, now, threading.Event())
            self._waiting.append(waiter)

        waiter.ready.wait(self._timeout)
        with self._lock:
            if not waiter.admitted:
                if waiter in self._waiting:
                    self._waiting.remove(waiter)
                raise QueueTimeout

    def _release(self) -> None:
        with self._lock:
            now = self._clock()
            self._expire(now)
            if not self._waiting:
                self._active -= 1
                return

            def rank(waiter: _Waiter) -> int:
                base = (Priority.INTERACTIVE, Priority.COMPACTION, Priority.BATCH).index(
                    waiter.priority
                )
                return max(0, base - int((now - waiter.arrived) / self._aging))

            # min is stable. Once promoted to the top class, the oldest request wins.
            winner = min(self._waiting, key=rank)
            self._waiting.remove(winner)
            winner.admitted = True
            winner.ready.set()

    @contextmanager
    def slot(self, priority: Priority) -> Iterator[None]:
        self._acquire(priority)
        try:
            yield
        finally:
            self._release()
