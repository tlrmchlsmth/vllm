# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A primary tier owned outside the offload core."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence

import numpy as np

from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext

# Request id, pinned keys and index of the first newly cached key.
Cascade = Callable[[str, Collection[OffloadKey], int], None]


class RegionPrimary(ABC):
    """The primary tier of one cache group's keys, whose rows are an extra KV
    region allocated and evicted by its owner rather than by the CPU primary.

    The tiering manager routes the keys it `owns` here. Chunk ids are global
    rows of that region. The owner may change its index only from the
    scheduler thread: calls made on other threads are recorded and applied in
    `on_schedule_end`, and a key they cannot pin is reported pending.
    """

    @abstractmethod
    def owns(self, key: OffloadKey) -> bool: ...

    @property
    @abstractmethod
    def first_row(self) -> int:
        """Global row of the region's first row."""

    @abstractmethod
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        """HIT, readable and pinnable now; HIT_PENDING, being restored or
        readable but not pinnable on this thread; MISS otherwise."""

    @abstractmethod
    def can_restore_for(self, req_id: str) -> bool: ...

    @abstractmethod
    def prepare_read(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> np.ndarray:
        """Pin readable keys; returns their rows."""

    @abstractmethod
    def complete_read(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None: ...

    @abstractmethod
    def reserve_restores(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> bool:
        """Claim every one of `keys` for a restore into the region, or none."""

    @abstractmethod
    def cancel_restores(self, keys: Collection[OffloadKey]) -> None: ...

    @abstractmethod
    def allocate_restores(self, keys: Sequence[OffloadKey]) -> np.ndarray | None:
        """Rows to restore reserved keys into, or None (reservations dropped)."""

    @abstractmethod
    def complete_restore(
        self,
        keys: Collection[OffloadKey],
        success: bool,
        release: threading.Event | None = None,
    ) -> None:
        """A failed restore's row is reused only once `release` is set."""

    @abstractmethod
    def publication_pending(self, req_id: str) -> bool:
        """Whether the request may still publish keys."""

    @abstractmethod
    def forget(self, req_id: str) -> None: ...

    @abstractmethod
    def on_schedule_end(self, cascade: Cascade) -> dict[str, list[OffloadKey]]:
        """Publish restores and cascade pinned keys before releasing them.
        Return failed restores by request."""

    @abstractmethod
    def has_pending_work(self) -> bool: ...

    @abstractmethod
    def reset(self) -> None:
        """Drop restores and pins; every transfer must have finished."""
