from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from spark_serve.scheduler import Priority, PriorityScheduler, QueueFull, QueueTimeout

from .support import until


def test_aging_promotes_oldest_batch() -> None:
    now = 0.0
    scheduler = PriorityScheduler(1, 4, 60, 2, clock=lambda: now)
    order: list[str] = []

    def job(priority: Priority) -> None:
        with scheduler.slot(priority):
            order.append(priority.value)

    with ThreadPoolExecutor(max_workers=3) as pool:
        with scheduler.slot(Priority.INTERACTIVE):
            batch = pool.submit(job, Priority.BATCH)
            until(lambda: scheduler.queued == 1)
            now = 3.0
            compaction = pool.submit(job, Priority.COMPACTION)
            until(lambda: scheduler.queued == 2)
            now = 4.0
            interactive = pool.submit(job, Priority.INTERACTIVE)
            until(lambda: scheduler.queued == 3)
        for future in (batch, compaction, interactive):
            future.result(timeout=2)
    assert order == ["batch", "interactive", "compaction"]
    assert scheduler.active == scheduler.queued == 0


def test_expiry_at_release_and_no_queue_mode() -> None:
    now = 0.0
    scheduler = PriorityScheduler(1, 1, 10, 1, clock=lambda: now)

    def expire() -> None:
        with pytest.raises(QueueTimeout), scheduler.slot(Priority.BATCH):
            pytest.fail("an expired waiter was admitted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with scheduler.slot(Priority.INTERACTIVE):
            pending = pool.submit(expire)
            until(lambda: scheduler.queued == 1)
            now = 10.0
        pending.result(timeout=1)
    assert scheduler.active == scheduler.queued == 0
    scheduler = PriorityScheduler(1, 0, 1, 1)
    with (
        scheduler.slot(Priority.BATCH),
        pytest.raises(QueueFull),
        scheduler.slot(Priority.INTERACTIVE),
    ):
        pytest.fail("zero queue must reject")
    assert scheduler.active == 0


def test_release_on_exception() -> None:
    scheduler = PriorityScheduler(1, 1, 5, 1)
    with pytest.raises(RuntimeError), scheduler.slot(Priority.INTERACTIVE):
        raise RuntimeError
    with scheduler.slot(Priority.COMPACTION):
        assert scheduler.active == 1
    assert scheduler.active == 0
