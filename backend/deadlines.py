"""Sanitized deadline errors and bounded observation of owned tasks."""

from __future__ import annotations

import asyncio
from typing import TypeVar

T = TypeVar("T")


class InferenceDeadlineExceeded(RuntimeError):
    def __init__(self) -> None:
        super().__init__("Inference deadline exceeded")


class ShutdownIncomplete(RuntimeError):
    def __init__(self) -> None:
        super().__init__("Inference cleanup incomplete; supervisor must terminate this process")


class StreamFinalizationError(RuntimeError):
    """The owned generator terminated, but reported a finalization failure."""

    def __init__(self) -> None:
        super().__init__("Stream finalization failed")


def observe(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()


async def settled(tasks: set[asyncio.Task], seconds: float) -> bool:
    """Bound the observer, without pretending to kill cancellation-resistant code."""
    if not tasks:
        return True
    _, pending = await asyncio.wait(tasks, timeout=seconds)
    return not pending


async def shield_wait(target: asyncio.Future[T]) -> T:
    """Await `target` without cancelling it when the caller is cancelled.

    Compatibility workaround for CPython gh-156321 (spurious "exception in
    shielded future" logged on 3.14.0-3.14.8 and 3.15.0; fixed in 3.14.9 and
    3.15.1). Unlike `asyncio.shield()`, cancelling the waiter detaches its
    callback without registering an extra exception-logging hook on `target`.

    Contract: `target`'s owner must independently observe `target`'s terminal
    exception (e.g. via `observe` or `_consume_task_result`).
    """
    if target.done():
        return target.result()
    waiter: asyncio.Future[T] = asyncio.get_running_loop().create_future()

    def _on_target_done(done_target: asyncio.Future[T]) -> None:
        if waiter.done():
            return
        if done_target.cancelled():
            waiter.cancel()
        else:
            exc = done_target.exception()
            if exc is not None:
                waiter.set_exception(exc)
            else:
                waiter.set_result(done_target.result())

    target.add_done_callback(_on_target_done)
    try:
        return await waiter
    finally:
        target.remove_done_callback(_on_target_done)
        if waiter.done() and not waiter.cancelled():
            waiter.exception()
