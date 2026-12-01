"""Concurrency stress: snapshot creation races test writes on a tight pool.

Several independent rounds are run against fresh databases.  In every round a
snapshot attempt races a burst of test writes, then the harness asserts the
reserve invariant and that every production logical block can still be
written and that the snapshot (if created) still returns its captured bytes.

Run:  python3 -m unittest tests.test_concurrency -v
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from store import StorageError, Store  # noqa: E402
from replay import replay_capacity  # noqa: E402


class ConcurrencyStress(unittest.TestCase):
    ROUNDS = 25

    def test_snapshot_races_test_writers(self):
        for round_no in range(self.ROUNDS):
            with tempfile.TemporaryDirectory() as tmp:
                db = os.path.join(tmp, "c.db")
                s = Store(db)
                s.init_db()
                capacity, prod_n, test_n = 14, 6, 8
                s.setup(capacity, prod_n, test_n)
                # Pre-existing production content, captured by the snapshot.
                original = {}
                rng = random.Random(round_no)
                for i in range(prod_n):
                    original[i] = f"orig-{i}-{rng.random()}".encode()
                    s.write_prod(i, original[i])

                start = threading.Barrier(7)
                outcomes = {"snap": None, "test_ok": 0, "test_refused": 0}
                lock = threading.Lock()

                def snapshotter():
                    start.wait()
                    try:
                        s.create_snapshot()
                        with lock:
                            outcomes["snap"] = "ok"
                    except StorageError as exc:
                        with lock:
                            outcomes["snap"] = exc.message

                def writer(n):
                    start.wait()
                    for i in range(10):
                        try:
                            s.write_test((n * 10 + i) % test_n,
                                         f"tw-{n}-{i}-{rng.random()}".encode())
                            with lock:
                                outcomes["test_ok"] += 1
                        except StorageError:
                            with lock:
                                outcomes["test_refused"] += 1

                threads = [threading.Thread(target=snapshotter)]
                threads += [threading.Thread(target=writer, args=(n,)) for n in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                d = s.summary()
                self.assertGreaterEqual(
                    d["free_blocks"], d["reserved_blocks"],
                    f"round {round_no}: reserve broken {d}")
                self.assertLessEqual(d["used_physical_blocks"], capacity)

                # Every production block must still accept a fresh write.
                for i in range(prod_n):
                    s.write_prod(i, f"after-{round_no}-{i}".encode())
                for i in range(prod_n):
                    self.assertEqual(s.read_prod(i)["data"],
                                     f"after-{round_no}-{i}".encode())

                if outcomes["snap"] == "ok":
                    # Snapshot read-back must show the pre-run content.
                    for i in range(prod_n):
                        self.assertEqual(s.read_snapshot(1, i)["data"], original[i],
                                         f"round {round_no} block {i} snapshot changed")
                else:
                    self.assertIsInstance(outcomes["snap"], str)
                    self.assertEqual(s.summary()["snapshots"], [])

                # The contention-written log must still replay exactly:
                # same-capacity replay reproduces every verdict and figure.
                log = s.recent_log()
                self.assertEqual([r["seq"] for r in log],
                                 list(range(1, len(log) + 1)),
                                 f"round {round_no}: gaps in op log")
                result = replay_capacity(s, capacity)
                self.assertEqual(result["baseline_mismatches"], [],
                                 f"round {round_no}: replay diverged from log")

    def test_parallel_test_writers_never_break_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Store(os.path.join(tmp, "c.db"))
            s.init_db()
            s.setup(20, 6, 10)
            s.create_snapshot()
            errors = []
            stop = threading.Event()

            def writer(n):
                while not stop.is_set():
                    try:
                        s.write_test(n, os.urandom(16))
                    except StorageError:
                        pass          # refusals are legitimate
                    except Exception as exc:  # noqa: BLE001 - report anything odd
                        errors.append(repr(exc))
                    d = s.summary()
                    if d["free_blocks"] < d["reserved_blocks"]:
                        errors.append(f"reserve broken {d}")
                        stop.set()

            threads = [threading.Thread(target=writer, args=(n,)) for n in range(10)]
            for t in threads:
                t.start()
            for _ in range(300):
                try:
                    s.write_prod(random.randrange(6), os.urandom(16))
                except StorageError as exc:
                    errors.append(f"production blocked: {exc.message}")
            stop.set()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(replay_capacity(s, 20)["baseline_mismatches"], [])


if __name__ == "__main__":
    unittest.main()
