import signal
import threading
from types import SimpleNamespace

from trading_intelligence.video import worker


def test_memory_guard_requests_worker_termination_above_configured_limit():
    stopped = threading.Event()
    killed = []

    class FakeProcess:
        def memory_info(self):
            return SimpleNamespace(rss=20 * 1024 * 1024)

        def children(self, recursive=True):
            return []

    thread = threading.Thread(
        target=worker._memory_guard_loop,
        args=(stopped, 10),
        kwargs={
            "interval_seconds": 0.01,
            "process_factory": lambda: FakeProcess(),
            "kill_function": lambda pid, sig: killed.append((pid, sig)),
        },
    )
    thread.start()
    thread.join(timeout=1)
    stopped.set()

    assert not thread.is_alive()
    assert len(killed) == 1
    assert killed[0][1] == signal.SIGTERM


def test_worker_cpu_affinity_restricts_available_logical_cpus(monkeypatch):
    class FakeProcess:
        def __init__(self):
            self.affinity = [0, 1, 2, 3]

        def cpu_affinity(self, value=None):
            if value is not None:
                self.affinity = value
            return self.affinity

    process = FakeProcess()
    monkeypatch.setattr(worker.psutil, "Process", lambda: process)

    assert worker.apply_cpu_affinity(2) is True
    assert process.affinity == [0, 1]
