"""Tests for the persistent operation log and the what-if capacity replay.

Run:  python3 -m unittest tests.test_replay -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from store import LOG_LIMIT, StorageError, Store  # noqa: E402
from replay import OP_LABELS, replay_capacity  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "t.db")
        self.s = Store(self.db)
        self.s.init_db()

    def tearDown(self):
        self.tmp.cleanup()

    def replay(self, capacity):
        return replay_capacity(self.s, capacity)


class OperationLog(Base):
    def test_accepted_and_refused_ops_are_recorded(self):
        self.s.setup(12, 4, 12)
        self.s.write_prod(0, b"p0")                  # used 1
        self.s.create_snapshot()                     # free 11 >= prod 4: ok
        for i in range(7):
            self.s.write_test(i, f"t{i}".encode())  # headroom 7 -> 0
        with self.assertRaises(StorageError):
            self.s.write_test(7, b"no")             # refused, but recorded
        with self.assertRaises(StorageError):
            self.s.create_snapshot()                # one snapshot already
        self.s.delete_snapshot(1)

        log = self.s.recent_log()
        self.assertEqual([r["op_type"] for r in log],
                         ["prod_write", "snapshot_create"]
                         + ["test_write"] * 8
                         + ["snapshot_create", "snapshot_delete"])
        self.assertEqual([r["accepted"] for r in log],
                         [1, 1] + [1] * 7 + [0, 0, 1])
        refused = log[9]
        self.assertIn("余量为零", refused["reason"])
        # The recorded accounting is the post-decision state of the pool.
        self.assertEqual(refused["used"], 8)
        self.assertEqual(refused["reserve"], 4)

    def test_refused_row_records_unchanged_data(self):
        self.s.setup(6, 4, 4)
        self.s.write_test(0, b"keep")
        self.s.write_test(1, b"keep2")
        with self.assertRaises(StorageError):
            self.s.write_test(2, b"x")       # headroom 0 -> refused
        # Refusal rolled the business change back yet left an audit row.
        self.assertEqual(self.s.read_test(2)["data"], b"")
        self.assertEqual(self.s.read_test(0)["data"], b"keep")
        self.assertEqual(len(self.s.recent_log()), 3)

    def test_log_is_capped_at_first_32_decisions(self):
        self.s.setup(40, 8, 20)
        for i in range(40):
            try:
                self.s.write_test(i % 20, f"t{i}".encode())
            except StorageError:
                pass
        log = self.s.recent_log()
        self.assertEqual(len(log), LOG_LIMIT)
        self.assertEqual([r["seq"] for r in log], list(range(1, LOG_LIMIT + 1)))

    def test_log_survives_store_restart(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"a")
        self.s.create_snapshot()
        with self.assertRaises(StorageError):
            self.s.create_snapshot()  # duplicate -> refused
        before = self.s.recent_log()

        reopened = Store(self.db)       # new handle, same SQLite file
        after = reopened.recent_log()
        self.assertEqual([(r["seq"], r["op_type"], r["accepted"],
                           r["used"], r["reserve"], r["reason"])
                          for r in before],
                         [(r["seq"], r["op_type"], r["accepted"],
                           r["used"], r["reserve"], r["reason"])
                          for r in after])

    def test_setup_and_reads_are_not_logged(self):
        self.s.setup(10, 4, 4)
        self.s.read_prod(0)
        self.s.read_test(0)
        self.assertEqual(self.s.recent_log(), [])


class ReplayFidelity(Base):
    def fill_history(self):
        # Mix of both volumes, snapshot create/delete and refusals.
        self.s.setup(12, 5, 8)
        for i in range(3):
            self.s.write_prod(i, f"p{i}".encode())
        self.s.create_snapshot()
        for i in range(3):
            self.s.write_prod(i, f"q{i}".encode())       # COW
        for i in range(8):
            try:
                self.s.write_test(i, f"t{i}".encode())
            except StorageError:
                pass                                     # some refused
        self.s.delete_snapshot(1)
        for i in range(4, 8):                            # use freed space
            try:
                self.s.write_test(i, f"u{i}".encode())
            except StorageError:
                pass
        with self.assertRaises(StorageError):
            self.s.create_snapshot()                     # free < prod now
        return self.s.recent_log()

    def test_same_capacity_reproduces_every_verdict(self):
        log = self.fill_history()
        result = self.replay(12)
        self.assertEqual(result["replayed_count"], len(log))
        self.assertEqual(result["baseline_mismatches"], [])
        self.assertIsNone(result["first_change_seq"])
        for r, rec in zip(result["rows"], log):
            self.assertEqual(r["accepted"], bool(rec["accepted"]))
            self.assertEqual(r["reason"], rec["reason"])
            self.assertEqual(r["used"], rec["used"])
            self.assertEqual(r["reserve"], rec["reserve"])

    def test_smaller_capacity_flags_first_changed_op(self):
        self.fill_history()
        result = self.replay(8)
        self.assertIsNotNone(result["first_change_seq"])
        seq = result["first_change_seq"]
        changed = next(r for r in result["rows"] if r["seq"] == seq)
        # The first divergence must be a success->refusal (or reason change).
        self.assertTrue(changed["record_accepted"])
        self.assertFalse(changed["accepted"])
        self.assertTrue(changed["reason"])
        # Everything before the first change matches exactly.
        for r in result["rows"]:
            if r["seq"] < seq:
                self.assertEqual(r["accepted"], r["record_accepted"])
                self.assertEqual(r["reason"], r["record_reason"])

    def test_larger_capacity_turns_refusal_into_success(self):
        self.s.setup(8, 4, 8)
        for i in range(4):
            self.s.write_prod(i, f"p{i}".encode())
        for i in range(8):
            try:
                self.s.write_test(i, f"t{i}".encode())
            except StorageError:
                pass
        refusals = [r for r in self.s.recent_log() if not r["accepted"]]
        self.assertTrue(refusals)

        bigger = self.replay(14)
        # With a bigger pool every recorded test write fits.
        self.assertTrue(all(r["accepted"] for r in bigger["rows"]
                            if r["op_type"] == "test_write"))
        first = bigger["first_change_seq"]
        self.assertIsNotNone(first)
        self.assertEqual(first, refusals[0]["seq"])
        # Accounting after each step is still internally consistent.
        for r in bigger["rows"]:
            self.assertLessEqual(r["used"], 14)
            self.assertGreaterEqual(14 - r["used"], r["reserve"])

    def test_replay_does_not_touch_live_pool(self):
        self.fill_history()
        before = self.s.summary()
        before_log = self.s.recent_log()
        self.replay(6)
        self.replay(20)
        self.assertEqual(self.s.summary(), before)
        self.assertEqual(self.s.recent_log(), before_log)

    def test_replay_validates_candidate(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"x")
        with self.assertRaises(StorageError):
            replay_capacity(self.s, 3)       # below prod block count
        with self.assertRaises(StorageError):
            replay_capacity(self.s, 0)
        with self.assertRaises(StorageError):
            replay_capacity(self.s, "nope")

    def test_all_op_types_have_labels(self):
        for op in ("prod_write", "test_write",
                   "snapshot_create", "snapshot_delete"):
            self.assertIn(op, OP_LABELS)


class ReplayConcurrency(Base):
    def test_concurrent_decisions_keep_a_consistent_log(self):
        self.s.setup(14, 6, 14)
        self.s.write_prod(0, b"p0")
        barrier = threading.Barrier(9)
        accepted = []
        lock = threading.Lock()

        def snap():
            barrier.wait()
            try:
                self.s.create_snapshot()
                with lock:
                    accepted.append("snap")
            except StorageError:
                pass

        def writer(n):
            barrier.wait()
            for i in range(6):
                try:
                    self.s.write_test((n * 6 + i) % 14, f"w{n}-{i}".encode())
                    with lock:
                        accepted.append(1)
                except StorageError:
                    pass

        threads = [threading.Thread(target=snap)]
        threads += [threading.Thread(target=writer, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        log = self.s.recent_log()
        # No gaps or duplicates in the sequence; every decision logged once.
        self.assertEqual([r["seq"] for r in log],
                         list(range(1, len(log) + 1)))
        self.assertTrue(all(r["used"] >= 0 and r["reserve"] >= 0 for r in log))
        # And the replay engine still reproduces all of them.
        result = self.replay(14)
        self.assertEqual(result["baseline_mismatches"], [])


class ReplayRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from app import create_app
        self.app = create_app(os.path.join(self.tmp.name, "app.db"))
        self.c = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_replay_route_renders_table(self):
        self.c.post("/setup", data={"capacity": 8, "prod_blocks": 4,
                                    "test_blocks": 6})
        for i in range(4):
            self.c.post("/prod/write", data={"block": i, "data": f"p{i}"})
        for i in range(6):
            self.c.post("/test/write", data={"block": i, "data": f"t{i}"})
        body = self.c.get("/").data.decode()
        self.assertIn("操作记录", body)

        r = self.c.post("/replay", data={"capacity": 12})
        self.assertEqual(r.status_code, 200)
        body = r.data.decode()
        self.assertIn("容量复盘", body)
        self.assertIn("原池判定", body)
        self.assertIn("复盘判定", body)

    def test_replay_route_rejects_bad_capacity(self):
        self.c.post("/setup", data={"capacity": 8, "prod_blocks": 4,
                                    "test_blocks": 4})
        r = self.c.post("/replay", data={"capacity": 2})
        self.assertEqual(r.status_code, 400)
        self.assertIn("备选池容量必须不小于", r.data.decode())


if __name__ == "__main__":
    unittest.main()
