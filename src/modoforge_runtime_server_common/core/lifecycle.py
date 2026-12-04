"""Lifecycle coordination for long-lived runtime server sessions."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


class ServerLifecycle:
    def __init__(
        self,
        *,
        shutdown_hooks: tuple[Callable[[], Any], ...] = (),
        close_hooks: tuple[Callable[[], Any], ...] = (),
    ) -> None:
        self._shutdown_hooks = shutdown_hooks
        self._close_hooks = close_hooks
        self.accepting_requests = True
        self.stopping = False
        self.closed = False

    async def begin_shutdown(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        self.accepting_requests = False
        for hook in self._shutdown_hooks:
            result = hook()
            if inspect.isawaitable(result):
                await result

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self.begin_shutdown()
        for hook in self._close_hooks:
            result = hook()
            if inspect.isawaitable(result):
                await result


__all__ = ["ServerLifecycle"]
