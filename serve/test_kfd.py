"""serve/kfd.py: KFD queue evictions of the engine read from a fake /sys/class/kfd/kfd/proc tree - a process's
evicted time, the container case (its PIDs are not the host's), a --bench run's jump, the server's watch, the switch."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve import kfd


class Kfd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "proc"
        self.root.mkdir()

    def put(self, pid: int, ms: int, gpus=(57234, 61002)):
        for g in gpus:                                         # (the same value in every stats_* of a process)
            d = self.root / str(pid) / f"stats_{g}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "evicted_ms").write_text(f"{ms}\n")

    def test_a_process_evicted_time(self):
        self.assertIsNone(kfd.evicted_ms(4242, str(self.root)))
        self.put(4242, 0)
        self.assertEqual(kfd.evicted_ms(4242, str(self.root)), 0)
        self.put(4242, 7100)
        self.assertEqual(kfd.evicted_ms(4242, str(self.root)), 7100)
        (self.root / "4242" / "stats_57234" / "evicted_ms").write_text("garbage\n")
        self.assertEqual(kfd.evicted_ms(4242, str(self.root)), 7100)   # (a stats_* that does not read: the others)
        self.put(9, 3)
        self.assertEqual(kfd.every_process(str(self.root)), {4242: 7100, 9: 3})

    def test_the_engines_pid_or_every_gpu_process(self):
        self.put(4242, 10)
        self.put(5151, 20)
        self.assertEqual(kfd.read([4242], str(self.root)), ({4242: 10}, True))
        # a container: the engine is PID 37 there, KFD knows it as 5151 - every GPU process instead
        self.assertEqual(kfd.read([37], str(self.root)), ({4242: 10, 5151: 20}, False))

    def test_a_bench_runs_jump(self):
        self.put(5151, 100)
        before = kfd.snapshot((), str(self.root))
        self.assertEqual(kfd.since(before, (), str(self.root)), 0)
        self.put(5151, 4300)                                   # the run: 4.2 s evicted
        self.put(6262, 50)                                     # (a process that came up during the run)
        self.assertEqual(kfd.since(before, (), str(self.root)), 4200)
        self.assertEqual(kfd.since({}, (), str(self.root)), 0)
        own = kfd.snapshot([5151], str(self.root))
        self.put(5151, 4400)
        self.assertEqual(kfd.since(own, [5151], str(self.root)), 100)

    def test_the_servers_watch_says_each_jump(self):
        said = []
        pids = [4242]
        self.put(4242, 1000)
        w = kfd.Watch(lambda: pids, said.append, every_s=2.0, min_ms=100, root=str(self.root))
        self.assertEqual(w.check(), 0)                         # the first reading: the baseline
        self.put(4242, 1050)
        self.assertEqual(w.check(), 50)                        # under min_ms: not said
        self.assertEqual(said, [])
        self.put(4242, 30050)
        self.assertEqual(w.check(), 29000)
        self.assertEqual(len(said), 1)
        self.assertIn("KFD evicted the engine's GPU queues for 29.0 s", said[0])
        self.assertIn("MAYA_HIP_MLOCK_PINNED", said[0])
        self.assertEqual((w.total_ms, w.events), (29000, 1))
        # an engine restarted with a new PID: a new baseline, not a jump
        pids[:] = [4343]
        self.put(4343, 500)
        w.check()
        self.put(4343, 900)
        self.assertEqual(w.check(), 400)
        self.assertIn("29.4 s in 2 event(s)", said[-1])

    def test_inside_a_container_it_says_whose(self):
        said = []
        self.put(5151, 0)
        w = kfd.Watch(lambda: [37], said.append, root=str(self.root))
        w.check()
        self.put(5151, 2000)
        w.check()
        self.assertIn("a process on this machine (the engine's, as one engine runs on the cards)", said[0])

    def test_the_switch(self):
        with patch.object(kfd, "available", return_value=True), patch.object(kfd.os, "name", "posix"):
            self.assertTrue(kfd.from_env({}, "hip"))
            self.assertFalse(kfd.from_env({}, "cuda"))
            self.assertFalse(kfd.from_env({"MAYA_KFD_WATCH": "0"}, "hip"))
            self.assertFalse(kfd.from_env({"STRATA_KFD_WATCH": "off"}, "hip"))
        with patch.object(kfd, "available", return_value=False):
            self.assertFalse(kfd.from_env({}, "hip"))         # (no amdgpu driver: nothing to read)

    def test_the_server_starts_it_for_amd(self):
        import serve.server as SV
        src = Path(SV.__file__).read_text(encoding="utf-8")
        self.assertIn("kfd.from_env(", src)
        self.assertIn("kfd.Watch(", src)
        self.assertTrue(os.path.basename(kfd.KFD_PROC) == "proc")


if __name__ == "__main__":
    unittest.main()
