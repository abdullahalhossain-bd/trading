"""Portable, dependency-free memory checks for local inference."""

from __future__ import annotations

import os


class InsufficientMemoryError(RuntimeError):
    """Raised when a local model should not be started under current memory pressure."""


def available_memory_mb() -> int | None:
    """Return currently available physical memory in MiB when the OS exposes it."""
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullAvailPhys // (1024 * 1024))
        except (AttributeError, OSError, TypeError, ValueError):
            return None

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return max(0, page_size * available_pages // (1024 * 1024))


def require_available_memory(minimum_mb: int) -> int | None:
    """Fail before model initialization when known free RAM is below the configured floor.

    A value of zero disables admission control. Unknown OS memory information is
    reported as unavailable and does not block inference.
    """
    if minimum_mb < 0:
        raise ValueError("minimum_mb must be >= 0")
    if minimum_mb == 0:
        return None

    available_mb = available_memory_mb()
    if available_mb is not None and available_mb < minimum_mb:
        raise InsufficientMemoryError(
            "Not enough available RAM to start local speech recognition: "
            f"{available_mb} MiB available, {minimum_mb} MiB required by the "
            "configured safety threshold. Close memory-heavy applications and retry. "
            "This threshold prevents predictable allocation failures; it does not "
            "guarantee that the model will fit."
        )
    return available_mb
