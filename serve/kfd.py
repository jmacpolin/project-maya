"""KFD queue evictions of the engine (AMD on Linux): the time the kernel driver kept its GPU queues stopped.

While KFD has a process's GPU queues evicted, that process runs nothing on any GPU: an answer stalls for that long, and
a speed measured over it says something about the host, not about Maya. The commonest cause on a discrete card is a
KFD userptr invalidation: the kernel's page reclaim or compaction moved a page of registered (pinned) host memory, and
KFD stops every queue of the process until the buffer is valid again - seconds for a large one. KFD sums that time per
process in /sys/class/kfd/kfd/proc/<pid>/stats_<gpu id>/evicted_ms (the same value in every stats_* of a process).
Measured on Radeon PRO V620s (gfx1030) by jmacpolin/vllm-rdna (docs/rdna2/rdna-ar-wedge-2026-11-04.md,
pinned-host-evictions-2026-11-05.md, tools/rdna/port_v031/kfd_evictions.py): 4-29 s per event under memory pressure.
The engine's pinned memory is locked against it where that matters (MAYA_HIP_MLOCK_PINNED); this watch says when it
happens anyway.

  Watch: the server's thread - every few seconds, a jump is one line in the log (MAYA_KFD_WATCH=0: off).
  snapshot() / since(): --bench's before and after - the evicted time over a run, which marks its numbers.

KFD names its folders by the process's PID as the host sees it. Inside a container (its own PID namespace) the
engine's PID is another number, so where no folder has the engine's PID the watch reads every GPU process on the
machine instead, and says so (one engine on the cards at a time: that is the engine).
"""
from __future__ import annotations

import glob
import os
import threading
import time
from collections.abc import Callable

KFD_PROC = "/sys/class/kfd/kfd/proc"


def available(root: str = KFD_PROC) -> bool:
    """Whether this machine's kernel exposes KFD's per-process statistics (an AMD GPU with the amdgpu driver)."""
    return os.path.isdir(root)


def evicted_ms(pid: int, root: str = KFD_PROC) -> int | None:
    """The total ms KFD kept this process's queues evicted; None without a KFD context (or a folder) for it."""
    values = []
    for path in glob.glob(f"{root}/{int(pid)}/stats_*/evicted_ms"):
        try:
            with open(path, encoding="ascii") as f:
                values.append(int(f.read().split()[0]))
        except (OSError, ValueError, IndexError):
            continue
    return max(values) if values else None


def every_process(root: str = KFD_PROC) -> dict[int, int]:
    """{pid: evicted ms} of every process with a KFD context, as the host numbers them."""
    out = {}
    try:
        names = os.listdir(root)
    except OSError:
        return out
    for name in names:
        if name.isdigit():
            ms = evicted_ms(int(name), root)
            if ms is not None:
                out[int(name)] = ms
    return out


def read(pids, root: str = KFD_PROC) -> tuple[dict[int, int], bool]:
    """({pid: evicted ms}, whether those are the given PIDs): the given processes where KFD has folders for them, else
    every GPU process on the machine (a container: its PIDs are not the host's)."""
    own = {}
    for pid in pids:
        ms = evicted_ms(pid, root)
        if ms is not None:
            own[pid] = ms
    if own:
        return own, True
    return every_process(root), False


def snapshot(pids=(), root: str = KFD_PROC) -> dict:
    """For since(): what KFD says now (every GPU process on the machine too, for a container)."""
    own, mine = read(pids, root)
    return {"own": own, "mine": mine, "all": every_process(root), "t": time.time()}


def since(before: dict, pids=(), root: str = KFD_PROC) -> int:
    """The ms of evictions after `before` (snapshot()): the largest jump of one process (all of a process's GPUs stop
    together, and Maya's engine is one process), over the given processes or every GPU process on the machine."""
    if not before:
        return 0
    now = every_process(root)
    if before.get("mine"):
        cur, _ = read(pids, root)
        base = before.get("own") or {}
        jumps = [ms - base.get(pid, ms) for pid, ms in cur.items()]
    else:
        base = before.get("all") or {}
        jumps = [ms - base.get(pid, 0) for pid, ms in now.items()]
    return max([0] + [j for j in jumps if j > 0])


class Watch:
    """The server's eviction watch: every `every_s` seconds, KFD's evicted time of the engine's processes (pids(): the
    PIDs to watch now - engines restart) and one line through `say` for each jump of at least `min_ms`."""

    def __init__(self, pids: Callable[[], list], say: Callable[[str], None], every_s: float = 2.0,
                 min_ms: int = 100, root: str = KFD_PROC):
        self.pids, self.say, self.every_s, self.min_ms, self.root = pids, say, every_s, min_ms, root
        self.last: dict[int, int] = {}
        self.total_ms = 0
        self.events = 0
        self.mine: bool | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def check(self) -> int:
        """One reading: the ms evicted since the last one (logged when at least min_ms), 0 for the first."""
        now, mine = read(list(self.pids() or []), self.root)
        if mine != self.mine:                          # (the first reading, or the engine's PID came into view)
            self.mine, self.last = mine, dict(now)
            return 0
        jump = 0
        for pid, ms in now.items():
            if pid in self.last and ms > self.last[pid]:
                jump = max(jump, ms - self.last[pid])
        self.last = dict(now)
        if jump >= self.min_ms:
            self.total_ms += jump
            self.events += 1
            who = "the engine's GPU queues" if mine else "the GPU queues of a process on this machine (the engine's, " \
                                                         "as one engine runs on the cards)"
            self.say(f"[maya] KFD evicted {who} for {jump / 1000:.1f} s in the last {self.every_s:.0f} s "
                     f"({self.total_ms / 1000:.1f} s in {self.events} event(s) since the start): nothing ran on the "
                     "GPUs meanwhile, so an answer stalled for that long - most often the kernel moved pinned host "
                     "memory (reclaim or compaction; MAYA_HIP_MLOCK_PINNED, vm.compact_unevictable_allowed=0 and an "
                     "unlimited memlock keep it away - docs/AMD_MAYA.md)")
        return jump

    def _run(self):
        while not self._stop.wait(self.every_s):
            try:
                self.check()
            except Exception:                          # noqa: BLE001 - a reading that fails is skipped, never fatal
                pass

    def start(self) -> "Watch":
        try:
            self.check()
        except Exception:                              # noqa: BLE001
            pass
        self._thread = threading.Thread(target=self._run, name="maya-kfd-watch", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()


def from_env(env, backend: str | None) -> bool:
    """Whether the server watches: AMD (backend hip) on Linux with KFD's statistics there, unless MAYA_KFD_WATCH=0."""
    v = str(env.get("MAYA_KFD_WATCH") or env.get("STRATA_KFD_WATCH") or "").strip().lower()
    if v in ("0", "off", "no", "false"):
        return False
    return backend == "hip" and os.name == "posix" and available()
