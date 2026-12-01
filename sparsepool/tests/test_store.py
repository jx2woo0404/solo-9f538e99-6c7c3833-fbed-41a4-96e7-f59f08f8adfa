"""Behavioural tests: sparse reads, snapshot isolation, reserve, concurrency.

Run:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import random
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from store import StorageError, Store  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "t.db")
        self.s = Store(self.db)
        self.s.init_db()

    def tearDown(self):
        self.tmp.cleanup()

    def invariant(self):
        d = self.s.summary()
        self.assertGreaterEqual(d["free_blocks"], d["reserved_blocks"],
                                f"reserve broken: {d}")
        # Snapshot-shared blocks are production blocks and are counted once;
        # blocks only a snapshot holds add on top; each test row owns a block.
        self.assertEqual(d["used_physical_blocks"],
                         d["prod_used_blocks"] + d["snap_only_blocks"]
                         + d["test_used_blocks"],
                         f"accounting does not add up: {d}")
        return d


class SparseReadsAndSnapshot(Base):
    def test_unwritten_reads_zero(self):
        self.s.setup(10, 4, 4)
        self.assertEqual(self.s.read_prod(0)["data"], b"")
        self.assertEqual(self.s.read_prod(0)["size"], 0)

    def test_snapshot_freezes_content(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"before")
        self.s.create_snapshot()
        self.s.write_prod(0, b"after")
        self.assertEqual(self.s.read_prod(0)["data"], b"after")
        self.assertEqual(self.s.read_snapshot(1, 0)["data"], b"before")
        self.assertEqual(self.s.read_snapshot(1, 1)["data"], b"")

    def test_snapshot_isolated_per_block(self):
        self.s.setup(20, 6, 6)
        for i in range(6):
            self.s.write_prod(i, f"v{i}".encode())
        self.s.create_snapshot()
        for i in range(6):
            self.s.write_prod(i, f"n{i}".encode())
        for i in range(6):
            self.assertEqual(self.s.read_snapshot(1, i)["data"], f"v{i}".encode())
            self.assertEqual(self.s.read_prod(i)["data"], f"n{i}".encode())

    def test_snapshot_delete_releases_space(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"x")
        self.s.create_snapshot()
        self.assertEqual(self.invariant()["snap_shared_blocks"], 1)
        self.s.delete_snapshot(1)
        d = self.invariant()
        self.assertEqual(d["snap_shared_blocks"], 0)
        self.assertEqual(d["snap_only_blocks"], 0)

    def test_only_one_snapshot(self):
        self.s.setup(20, 4, 4)
        self.s.create_snapshot()
        with self.assertRaises(StorageError):
            self.s.create_snapshot()

    def test_unwritten_block_reads_zero_in_snapshot_after_writes(self):
        self.s.setup(20, 5, 5)
        self.s.write_prod(0, b"a")
        self.s.create_snapshot()
        self.s.write_prod(1, b"b")
        self.assertEqual(self.s.read_snapshot(1, 1)["data"], b"")

    def test_snapshot_survives_test_refusal(self):
        # A refused test write never touches existing data or the snapshot.
        self.s.setup(8, 4, 8)
        self.s.write_prod(0, b"keep")
        self.s.create_snapshot()
        i = 0
        while True:
            try:
                self.s.write_test(i, f"t{i}".encode())
                i += 1
            except StorageError:
                break
        with self.assertRaises(StorageError):
            self.s.write_test(i, b"one-too-many")
        self.assertEqual(self.s.read_snapshot(1, 0)["data"], b"keep")
        self.assertEqual(self.s.read_prod(0)["data"], b"keep")
        self.assertEqual(self.s.read_test(i)["data"], b"")


class ProductionReserve(Base):
    def test_every_prod_block_rewritable_with_snapshot(self):
        # The pool must hold one spare per production block at capture time,
        # which is exactly what keeps every block rewritable while the
        # snapshot is kept.
        self.s.setup(16, 8, 2)
        for i in range(8):
            self.s.write_prod(i, f"old{i}".encode())
        self.s.create_snapshot()
        for i in range(8):
            self.s.write_prod(i, f"new{i}".encode())
        for i in range(8):
            self.assertEqual(self.s.read_prod(i)["data"], f"new{i}".encode())
            self.assertEqual(self.s.read_snapshot(1, i)["data"], f"old{i}".encode())
        self.invariant()

    def test_prod_can_refill_after_snapshot_on_tight_pool(self):
        # Snapshot on empty pool, then fill every production block.
        self.s.setup(6, 6, 2)
        self.s.create_snapshot()
        for i in range(6):
            self.s.write_prod(i, f"x{i}".encode())
        self.invariant()
        for i in range(6):
            self.s.write_prod(i, f"y{i}".encode())
        self.invariant()

    def test_prod_ignores_test_reservation(self):
        self.s.setup(10, 5, 5)
        # Give the test volume as much as it may take.
        while True:
            try:
                self.s.write_test(0, b"t")
                break
            except StorageError:
                self.fail("first test write must succeed")
        self.s.create_snapshot()
        for i in range(5):
            self.s.write_prod(i, f"p{i}".encode())   # must all succeed
        self.invariant()


class TestVolumeHeadroom(Base):
    def test_zero_margin_still_overwrites_own_block(self):
        self.s.setup(10, 4, 6)
        for i in range(4):
            self.s.write_prod(i, bytes([65 + i]))
        self.s.write_test(0, b"first")
        # Consume all headroom.
        i = 1
        while True:
            try:
                self.s.write_test(i, f"t{i}".encode())
                i += 1
            except StorageError:
                break
        d = self.invariant()
        self.assertEqual(d["allocatable_to_test_blocks"], 0)
        owned = [b for b in range(6) if self.s.read_test(b)["data"]]
        self.assertTrue(owned)
        for b in owned:
            self.s.write_test(b, b"overwrite")     # all must succeed
        self.invariant()

    def test_new_block_refused_at_zero_margin(self):
        self.s.setup(6, 4, 4)
        for i in range(2):
            self.s.write_test(i, f"t{i}".encode())
        # used 2, reserve 4, free 4 -> headroom 0
        d = self.invariant()
        self.assertEqual(d["allocatable_to_test_blocks"], 0)
        with self.assertRaises(StorageError):
            self.s.write_test(2, b"nope")
        self.assertEqual(self.s.read_test(2)["data"], b"")

    def test_test_cannot_eat_reserve(self):
        self.s.setup(10, 6, 5)
        self.s.write_prod(0, b"x")
        # headroom = 10 - 1 - 5 = 4, so only four test blocks may appear.
        for i in range(4):
            self.s.write_test(i, f"t{i}".encode())
        self.assertEqual(self.invariant()["allocatable_to_test_blocks"], 0)
        with self.assertRaises(StorageError):
            self.s.write_test(4, b"one-too-many")
        self.assertEqual(self.s.read_test(4)["data"], b"")
        self.invariant()

    def test_refused_writes_keep_data(self):
        self.s.setup(6, 4, 4)
        self.s.write_test(0, b"keep")
        self.s.write_test(1, b"keep2")
        before = self.invariant()
        with self.assertRaises(StorageError):
            self.s.write_test(2, b"no")
        after = self.invariant()
        self.assertEqual(before["used_physical_blocks"], after["used_physical_blocks"])
        self.assertEqual(self.s.read_test(0)["data"], b"keep")
        self.assertEqual(self.s.read_test(1)["data"], b"keep2")


class SnapshotRefusal(Base):
    def test_snapshot_refused_when_it_would_break_reserve(self):
        self.s.setup(6, 4, 4)
        for i in range(4):
            self.s.write_prod(i, f"p{i}".encode())
        self.s.write_test(0, b"a")
        self.s.write_test(1, b"b")     # used 6, free 0 < prod 4
        with self.assertRaises(StorageError):
            self.s.create_snapshot()
        d = self.invariant()
        self.assertEqual(d["snapshots"], [])
        for i in range(4):
            self.assertEqual(self.s.read_prod(i)["data"], f"p{i}".encode())
        self.assertEqual(self.s.read_test(0)["data"], b"a")


class Concurrency(Base):
    def test_parallel_snapshot_and_test_writes_keep_reserve(self):
        """A snapshot racing test writes must never break the reserve."""
        self.s.setup(12, 6, 12)
        self.s.write_prod(0, b"p0")
        self.s.write_prod(1, b"p1")
        errors, accepted = [], []
        barrier = threading.Barrier(9)

        def snap():
            barrier.wait()
            try:
                self.s.create_snapshot()
            except StorageError as exc:
                errors.append(("snap", exc.message))

        def test_writer(n):
            barrier.wait()
            for i in range(8):
                try:
                    self.s.write_test((n * 8 + i) % 12, f"w{n}-{i}".encode())
                    accepted.append(1)
                except StorageError:
                    pass

        threads = [threading.Thread(target=snap)]
        threads += [threading.Thread(target=test_writer, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        d = self.invariant()
        if d["snapshot_active"]:
            # Snapshot was taken; every production block must still be writable.
            for i in range(6):
                self.s.write_prod(i, f"final{i}".encode())
            self.invariant()

    def test_parallel_prod_and_test_writers(self):
        self.s.setup(20, 8, 8)
        self.s.create_snapshot()
        failures = []

        def prod(n):
            for i in range(20):
                try:
                    self.s.write_prod((n * 3 + i) % 8, f"p{n}-{i}".encode())
                except StorageError as exc:
                    failures.append(("prod", exc.message))

        def test(n):
            for i in range(20):
                try:
                    self.s.write_test((n * 3 + i) % 8, f"t{n}-{i}".encode())
                except StorageError:
                    pass

        threads = ([threading.Thread(target=prod, args=(n,)) for n in range(4)]
                   + [threading.Thread(target=test, args=(n,)) for n in range(4)])
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # Production must never be blocked by the snapshot.
        self.assertEqual(failures, [])
        self.invariant()

    def test_sqlite_integrity(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"a")
        self.s.create_snapshot()
        self.s.write_prod(0, b"b")
        self.s.write_test(0, b"c")
        conn = sqlite3.connect(self.db)
        try:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM pool WHERE refs < 0").fetchone()[0], 0)
        finally:
            conn.close()


class RandomisedSoak(Base):
    def test_random_operations(self):
        rng = random.Random(1234)
        self.s.setup(24, 10, 10)
        for _ in range(600):
            op = rng.random()
            try:
                if op < 0.40:
                    self.s.write_prod(rng.randrange(10),
                                      rng.choice([b"a", b"b", b"c", b"d"]))
                elif op < 0.80:
                    self.s.write_test(rng.randrange(10),
                                      rng.choice([b"a", b"e", b"f", b"g"]))
                elif op < 0.90:
                    self.s.create_snapshot()
                else:
                    if self.s.summary()["snapshots"]:
                        self.s.delete_snapshot(1)
            except StorageError:
                pass
            self.invariant()


if __name__ == "__main__":
    unittest.main()
