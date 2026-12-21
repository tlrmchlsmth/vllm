# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility functions for EPLB (Expert Parallel Load Balancing)."""

import contextlib
import threading

import torch


@contextlib.contextmanager
def device_stream(stream: torch.Stream | None):
    """Platform-agnostic context manager that activates *stream* as the
    current accelerator stream for the duration of the `with` block.
    A no-op when *stream* is `None`."""
    if stream is None:
        yield
        return
    prev = torch.accelerator.current_stream()
    torch.accelerator.set_stream(stream)
    try:
        yield
    finally:
        torch.accelerator.set_stream(prev)


class CpuGpuEvent:
    """Combines a CUDA event with a CPU threading event to enforce record->wait
    ordering across two threads.

    This class is designed for exactly two threads: one producer that calls
    record() and one consumer that calls wait(). Using it with more than two
    threads is not supported and will produce undefined behavior.

    CUDA events alone are insufficient for cross-thread synchronization because
    waiting on an unrecorded CUDA event is a no-op. The wait will return
    immediately instead of blocking. This class adds a threading.Event so
    that the waiting thread blocks on the CPU side until record() is called, at
    which point the CUDA event is guaranteed to be in-flight and event.wait() will
    correctly synchronize the GPU stream.
    """

    def __init__(self):
        self._event = torch.Event()
        self._recorded = threading.Event()

    def wait_for_record(self, timeout: float | None = None) -> bool:
        """Wait for the producer to publish the event on the CPU."""
        return self._recorded.wait(timeout)

    def wait(
        self, stream: torch.Stream | None = None, timeout: float | None = None
    ) -> bool:
        """Blocks the calling thread until record finishes. Used to guarantee that the
        record kernel is called before wait.

        Should only be called by the Async Eplb thread.

        Returns False if the CPU wait times out before record().
        """
        if not self.wait_for_record(timeout):
            return False
        self.wait_on_device(stream)
        return True

    def wait_on_device(self, stream: torch.Stream | None = None) -> None:
        """Consume the device event after wait_for_record() succeeds."""
        try:
            self._event.wait(stream)
        finally:
            # Clear even if the CUDA wait raises, so a faulted cycle does
            # not leave the event armed for the next iteration.
            self._recorded.clear()

    def ensure_unrecorded(self) -> None:
        """Check that the producer can publish a new signal."""
        if self._recorded.is_set():
            raise RuntimeError(
                "CpuGpuEvent.record() called before the previous event was "
                "consumed by wait()"
            )

    def record(self, stream: torch.Stream | None = None):
        """Unblocks the waiting thread after calling event.record().

        Should only be called by the main thread.
        """
        self.ensure_unrecorded()
        self._event = torch.Event()
        self._event.record(stream)
        self._recorded.set()
