"""Sparse block pool with a read-only snapshot — SQLite storage engine.

Model
-----
One pool of 4 KiB physical blocks is shared by three volumes:

* ``prod_blocks`` — production volume, one row per written logical block.
* ``snap_blocks`` — a read-only capture of the production volume.
* ``test_blocks`` — test volume, one row per written logical block.

Each logical row owns one physical block, except that a snapshot shares the
physical block production had at capture time (``refs = 2``).  Physical
blocks are never rewritten in place unless they are the sole reference of
the row doing the writing, so a snapshot's bytes stay frozen while
production moves on: the first production write after capture copies the
block out (copy-on-write).  ``refs`` is what makes "a shared block counts
once" true in the accounting.

Production reserve
------------------
While a snapshot exists the pool keeps this many free blocks for production:

    reserve = (prod_blocks - prod_written)   # never-written blocks: one each
            + pinned_blocks                  # written blocks still sharing a
                                             # physical block with the snapshot

Writing a never-written block spends one unit of the first term; rewriting a
pinned block spends one spare and permanently unpins that block.  Both costs
come out of free space, so test writes may only allocate from
``free - reserve``.  Every write re-checks ``free >= reserve`` after applying
its change and rolls back otherwise.  A production write always frees at
least as much reserve as it spends, so it can never be refused while that
invariant holds — a snapshot never stops a production block being rewritten.

Snapshot creation is checked up front: after capture ``pinned ==
prod_written``, so it requires ``free >= prod_blocks``.  Otherwise it is
refused and the transaction rolls back, leaving data and any existing
snapshot untouched.

At zero headroom a test block can still overwrite itself (its physical block
is uniquely owned), a net-zero change.

All mutations run inside ``BEGIN IMMEDIATE``, so read → decide → write is
atomic and a concurrent snapshot creation and test write cannot both consume
the same headroom.  Unwritten blocks read as zero bytes; snapshots read the
bytes captured at creation.
"""

from __future__ import annotations

import os
import random
import sqlite3
import threading
import time

BLOCK_SIZE = 4096
MAX_BLOCKS = 2_000_000
LOCK_RETRIES = 12
LOG_LIMIT = 32

# User-facing refusal messages, shared with the replay engine so a what-if
# rerun can compare rejection reasons byte for byte.
ERR_TEST_NO_HEADROOM = "余量为零：测试卷不能申请新块，只可覆盖自己已有的块。"
ERR_TEST_EATS_RESERVE = "空间不足：本次写入会侵占生产卷预留。"
ERR_GUARD = "空间不足：该操作会侵占生产卷预留，已拒绝并保持原数据不变。"
ERR_SNAP_EXISTS = "已存在一份只读快照，删除后才能再创建。"
ERR_SNAP_NO_SPACE = ("空间不足：创建快照后无法保证生产卷每块仍可重写；"
                     "快照未创建，原数据保持不变。")
ERR_SNAP_NOT_FOUND = "快照不存在。"
ERR_LBA_RANGE = "块号超出范围 0–{upper}。"

SCHEMA = """
CREATE TABLE IF NOT EXISTS pool (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    data BLOB    NOT NULL,
    refs INTEGER NOT NULL DEFAULT 0 CHECK (refs >= 0)
);

CREATE TABLE IF NOT EXISTS volumes (
    name        TEXT    PRIMARY KEY,
    block_count INTEGER NOT NULL CHECK (block_count > 0)
);

CREATE TABLE IF NOT EXISTS snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    prod_blocks INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS prod_blocks (
    lba     INTEGER PRIMARY KEY,
    phys_id INTEGER NOT NULL REFERENCES pool(id)
);

CREATE TABLE IF NOT EXISTS test_blocks (
    lba     INTEGER PRIMARY KEY,
    phys_id INTEGER NOT NULL REFERENCES pool(id)
);

CREATE TABLE IF NOT EXISTS snap_blocks (
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    lba         INTEGER NOT NULL,
    phys_id     INTEGER NOT NULL REFERENCES pool(id),
    PRIMARY KEY (snapshot_id, lba)
);

CREATE INDEX IF NOT EXISTS idx_snap_blocks_phys ON snap_blocks(phys_id);

CREATE TABLE IF NOT EXISTS op_log (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    op_type    TEXT    NOT NULL,
    volume     TEXT,
    lba        INTEGER,
    accepted   INTEGER NOT NULL,
    reason     TEXT,
    used       INTEGER NOT NULL,
    reserve    INTEGER NOT NULL,
    created_at TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_op_log_seq ON op_log(seq);
"""


class StorageError(Exception):
    """A user-facing refusal.  Nothing was committed."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.message = message
        self.status = status


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None,
                           check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = FULL")
    return conn


class Store:
    """Stateless handle; every call opens and closes its own connection."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        # Serialises mutating operations in this process so the persistent
        # op_log order matches the real block-pool decision order.  SQLite's
        # own write lock still serialises across connections/processes.
        self._mutation_lock = threading.RLock()
        try:
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        except OSError:
            pass  # surfaced clearly when the connection is opened

    # -- plumbing ---------------------------------------------------------

    def init_db(self) -> None:
        conn = _connect(self.db_path)
        try:
            conn.executescript(SCHEMA)
        finally:
            conn.close()

    def _tx(self, fn):
        """Run ``fn(conn)`` in BEGIN IMMEDIATE, retrying only lock contention.

        One write lock covers the whole read → decide → write sequence, which
        serialises concurrent snapshot creation and test writes.  A
        StorageError rolls back, so a refused operation leaves no trace.
        """
        last_exc = None
        for attempt in range(LOCK_RETRIES):
            conn = _connect(self.db_path)
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    result = fn(conn)
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
                conn.execute("COMMIT")
                return result
            except sqlite3.OperationalError as exc:
                text = str(exc).lower()
                if "locked" not in text and "busy" not in text:
                    raise
                last_exc = exc
                time.sleep(min(0.05 * (2 ** attempt), 1.0) * (0.5 + random.random()))
            finally:
                conn.close()
        raise StorageError("数据库繁忙，操作未执行，请重试。", 503) from last_exc

    def _read_tx(self, fn):
        conn = _connect(self.db_path)
        try:
            conn.execute("BEGIN")
            return fn(conn)
        finally:
            conn.close()

    # -- operation log ----------------------------------------------------

    @staticmethod
    def _insert_log(conn, entry: dict) -> None:
        # Only the first LOG_LIMIT decisions after pool initialisation are
        # recorded, so a what-if rerun can replay them from an empty pool in
        # the exact order the real pool judged them.
        if conn.execute("SELECT COUNT(*) AS n FROM op_log").fetchone()["n"] >= LOG_LIMIT:
            return
        conn.execute(
            """INSERT INTO op_log(op_type, volume, lba, accepted, reason,
                                  used, reserve, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (entry["op_type"], entry.get("volume"), entry.get("lba"),
             1 if entry["accepted"] else 0, entry.get("reason"),
             entry["used"], entry["reserve"], entry["created_at"]))

    def _log_refused(self, op_type: str, volume: str | None,
                     lba: int | None, reason: str) -> None:
        """Record a refusal in its own transaction.

        The business transaction rolled back (that is what keeps the data
        untouched), so the audit row needs a separate write.  It runs while
        the mutation lock is held, which keeps its position consistent with
        the actual decision order.
        """
        def op(conn):
            geo = self._geometry(conn)
            counts = self._counts(conn)
            self._insert_log(conn, {
                "op_type": op_type, "volume": volume, "lba": lba,
                "accepted": False, "reason": reason,
                "used": counts["used"],
                "reserve": self._reserve(geo, counts),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            })
        self._tx(op)

    def _mutate(self, op_type: str, volume: str | None, lba: int | None,
                fn):
        """Run a mutating operation and append its decision to the op log.

        Accepted decisions are logged inside the same transaction as the
        change itself, so an effective operation and its record can never
        drift apart.  A refused operation rolls the business transaction
        back and then gets a separate audit row describing the refusal.
        """
        with self._mutation_lock:
            def wrapped(conn):
                result = fn(conn)
                summary = result if isinstance(result, dict) else \
                    self._summary_locked(conn)
                self._insert_log(conn, {
                    "op_type": op_type, "volume": volume, "lba": lba,
                    "accepted": True,
                    "used": summary["used_physical_blocks"],
                    "reserve": summary["reserved_blocks"],
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S",
                                                time.gmtime()),
                })
                return result
            try:
                return self._tx(wrapped)
            except StorageError as exc:
                self._log_refused(op_type, volume, lba, exc.message)
                raise

    def recent_log(self, limit: int = LOG_LIMIT) -> list[dict]:
        """Most recent decisions, oldest first (for replay ordering)."""
        def op(conn):
            rows = conn.execute(
                """SELECT seq, op_type, volume, lba, accepted, reason,
                          used, reserve, created_at
                   FROM op_log ORDER BY seq DESC LIMIT ?""",
                (limit,)).fetchall()
            return [dict(r) for r in reversed(rows)]
        return self._read_tx(op)


    # -- geometry / accounting (inside a transaction) ---------------------

    @staticmethod
    def _geometry(conn) -> dict:
        rows = {r["name"]: r["block_count"]
                for r in conn.execute("SELECT name, block_count FROM volumes")}
        if not rows:
            raise StorageError("块池尚未初始化。", 400)
        return {"capacity": rows["pool"], "prod": rows["prod"], "test": rows["test"]}

    @staticmethod
    def _counts(conn) -> dict:
        used = conn.execute(
            "SELECT COUNT(*) AS n FROM pool WHERE refs > 0").fetchone()["n"]
        prod_written = conn.execute(
            "SELECT COUNT(*) AS n FROM prod_blocks").fetchone()["n"]
        test_used = conn.execute(
            "SELECT COUNT(*) AS n FROM test_blocks").fetchone()["n"]
        pinned = conn.execute(
            """SELECT COUNT(*) AS n FROM prod_blocks p
               WHERE EXISTS (SELECT 1 FROM snap_blocks s
                             WHERE s.phys_id = p.phys_id)"""
        ).fetchone()["n"]
        snap_only = conn.execute(
            """SELECT COUNT(*) AS n FROM (
                   SELECT DISTINCT phys_id FROM snap_blocks
                   EXCEPT SELECT phys_id FROM prod_blocks)"""
        ).fetchone()["n"]
        snap_count = conn.execute(
            "SELECT COUNT(*) AS n FROM snapshots").fetchone()["n"]
        return {"used": used, "prod_written": prod_written, "test_used": test_used,
                "pinned": pinned, "snap_only": snap_only, "snap_count": snap_count}

    @staticmethod
    def _reserve(geo, counts) -> int:
        """Free blocks the pool must keep available for production."""
        return (geo["prod"] - counts["prod_written"]) + counts["pinned"]

    def _guard(self, conn, geo) -> None:
        """Roll back unless the just-applied change still honours the reserve."""
        counts = self._counts(conn)
        free = geo["capacity"] - counts["used"]
        if counts["used"] > geo["capacity"] or free < self._reserve(geo, counts):
            raise StorageError(ERR_GUARD, 409)

    def _summary_locked(self, conn) -> dict:
        geo = self._geometry(conn)
        c = self._counts(conn)
        capacity = geo["capacity"]
        reserve = self._reserve(geo, c)
        free = capacity - c["used"]
        allocatable = max(0, free - reserve)
        snapshots = [
            {"id": r["id"], "created_at": r["created_at"], "block_count": geo["prod"]}
            for r in conn.execute("SELECT id, created_at FROM snapshots ORDER BY id")
        ]
        return {
            "block_size": BLOCK_SIZE,
            "block_bytes": BLOCK_SIZE,
            "capacity_blocks": capacity,
            "capacity_bytes": capacity * BLOCK_SIZE,
            "prod_blocks": geo["prod"],
            "test_blocks": geo["test"],
            "used_physical_blocks": c["used"],
            "prod_used_blocks": c["prod_written"],
            "snap_only_blocks": c["snap_only"],
            "snap_shared_blocks": c["pinned"],
            "test_used_blocks": c["test_used"],
            "reserved_blocks": reserve,
            "reserved_unfulfilled_blocks": geo["prod"] - c["prod_written"],
            "reserved_cow_blocks": c["pinned"],
            "free_blocks": free,
            "free_beyond_reserve_blocks": free - reserve,
            "allocatable_to_test_blocks": allocatable,
            "unallocated_blocks": max(0, allocatable - c["test_used"]),
            "snapshot_active": c["snap_count"] > 0,
            "snapshots": snapshots,
        }

    def summary(self):
        """Accounting snapshot, or ``None`` before the pool is configured."""
        def op(conn):
            if not conn.execute("SELECT COUNT(*) AS n FROM volumes").fetchone()["n"]:
                return None
            return self._summary_locked(conn)
        return self._read_tx(op)

    # -- pool helpers (inside a transaction) ------------------------------

    @staticmethod
    def _alloc(conn, payload: bytes) -> int:
        """Take a physical block, reusing a currently free row when possible."""
        slot = conn.execute(
            "SELECT id FROM pool WHERE refs = 0 ORDER BY id LIMIT 1").fetchone()
        if slot is not None:
            conn.execute("UPDATE pool SET data = ?, refs = 1 WHERE id = ?",
                         (payload, slot["id"]))
            return slot["id"]
        cur = conn.execute("INSERT INTO pool(data, refs) VALUES (?, 1)", (payload,))
        return cur.lastrowid

    @staticmethod
    def _release(conn, phys_id: int) -> None:
        conn.execute("UPDATE pool SET refs = refs - 1 WHERE id = ?", (phys_id,))

    @staticmethod
    def _refs(conn, phys_id: int) -> int:
        return conn.execute(
            "SELECT refs FROM pool WHERE id = ?", (phys_id,)).fetchone()["refs"]

    @staticmethod
    def _apply(conn, table: str, lba: int, row, payload: bytes):
        """Write ``payload`` into ``table[lba]``; return whether a block was spent.

        The row's physical block is rewritten in place only when it is that
        block's sole reference.  Shared blocks (a snapshot, or a previous
        copy) are copied out first, so live content is never clobbered.
        Returns True when a fresh physical block was taken.
        """
        if row is not None and Store._refs(conn, row["phys_id"]) == 1:
            old = conn.execute("SELECT data FROM pool WHERE id = ?",
                               (row["phys_id"],)).fetchone()
            if bytes(old["data"]) != payload:
                conn.execute("UPDATE pool SET data = ? WHERE id = ?",
                             (payload, row["phys_id"]))
            return False
        phys = Store._alloc(conn, payload)
        if row is None:
            conn.execute(f"INSERT INTO {table}(lba, phys_id) VALUES (?, ?)",
                         (lba, phys))
        else:
            conn.execute(f"UPDATE {table} SET phys_id = ? WHERE lba = ?",
                         (phys, lba))
            Store._release(conn, row["phys_id"])
        return True

    @staticmethod
    def _validate_lba(lba, block_count: int) -> int:
        if not isinstance(lba, int) or isinstance(lba, bool):
            raise StorageError("块号必须为整数。", 400)
        if lba < 0 or lba >= block_count:
            raise StorageError(ERR_LBA_RANGE.format(upper=block_count - 1), 400)
        return lba

    @staticmethod
    def _normalise_payload(data: bytes) -> bytes:
        if not data:
            raise StorageError("内容不能为空。", 400)
        if len(data) > BLOCK_SIZE:
            raise StorageError(f"内容不能超过 {BLOCK_SIZE} 字节。", 400)
        return data

    # -- setup ------------------------------------------------------------

    def is_configured(self) -> bool:
        return self._read_tx(
            lambda conn: conn.execute(
                "SELECT COUNT(*) AS n FROM volumes").fetchone()["n"] > 0)

    def setup(self, capacity_blocks: int, prod_blocks: int, test_blocks: int) -> dict:
        def op(conn):
            if conn.execute("SELECT COUNT(*) AS n FROM volumes").fetchone()["n"]:
                raise StorageError("块池已初始化，不能重新设定。", 409)
            for label, value in (("池容量", capacity_blocks),
                                 ("生产卷逻辑块数", prod_blocks),
                                 ("测试卷逻辑块数", test_blocks)):
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise StorageError(f"{label}必须为正整数。", 400)
                if value > MAX_BLOCKS:
                    raise StorageError(f"{label}不能超过 {MAX_BLOCKS}。", 400)
            if capacity_blocks < prod_blocks:
                raise StorageError(
                    f"池容量必须不小于生产卷逻辑块数（{prod_blocks}），"
                    "否则无法保证生产卷每块都能写入。", 400)
            conn.executemany(
                "INSERT INTO volumes(name, block_count) VALUES (?, ?)",
                [("pool", capacity_blocks), ("prod", prod_blocks), ("test", test_blocks)],
            )
            return self._summary_locked(conn)
        return self._tx(op)

    # -- production -------------------------------------------------------

    def write_prod(self, lba: int, data: bytes) -> dict:
        payload = self._normalise_payload(data)

        def op(conn):
            nonlocal lba
            geo = self._geometry(conn)
            lba = self._validate_lba(lba, geo["prod"])
            row = conn.execute(
                "SELECT phys_id FROM prod_blocks WHERE lba = ?", (lba,)).fetchone()
            self._apply(conn, "prod_blocks", lba, row, payload)
            # Production may always spend its own reserve, so this guard is a
            # safety net; it can only fire if the invariant was already broken.
            self._guard(conn, geo)
            return self._summary_locked(conn)
        return self._mutate("prod_write", "prod", lba, op)

    def read_prod(self, lba: int) -> dict:
        def op(conn):
            nonlocal lba
            geo = self._geometry(conn)
            lba = self._validate_lba(lba, geo["prod"])
            row = conn.execute(
                """SELECT p.data FROM prod_blocks b JOIN pool p ON p.id = b.phys_id
                   WHERE b.lba = ?""", (lba,)).fetchone()
            payload = bytes(row["data"]) if row else b""
            return {"volume": "prod", "block": lba, "size": len(payload), "data": payload}
        return self._read_tx(op)

    # -- test -------------------------------------------------------------

    def write_test(self, lba: int, data: bytes) -> dict:
        payload = self._normalise_payload(data)

        def op(conn):
            nonlocal lba
            geo = self._geometry(conn)
            lba = self._validate_lba(lba, geo["test"])
            row = conn.execute(
                "SELECT phys_id FROM test_blocks WHERE lba = ?", (lba,)).fetchone()
            if row is None:
                counts = self._counts(conn)
                headroom = (geo["capacity"] - counts["used"]
                            - self._reserve(geo, counts))
                if headroom < 1:
                    raise StorageError(
                        ERR_TEST_NO_HEADROOM
                        if headroom <= 0
                        else ERR_TEST_EATS_RESERVE, 409)
            self._apply(conn, "test_blocks", lba, row, payload)
            self._guard(conn, geo)
            return self._summary_locked(conn)
        return self._mutate("test_write", "test", lba, op)

    def read_test(self, lba: int) -> dict:
        def op(conn):
            nonlocal lba
            geo = self._geometry(conn)
            lba = self._validate_lba(lba, geo["test"])
            row = conn.execute(
                """SELECT p.data FROM test_blocks b JOIN pool p ON p.id = b.phys_id
                   WHERE b.lba = ?""", (lba,)).fetchone()
            payload = bytes(row["data"]) if row else b""
            return {"volume": "test", "block": lba, "size": len(payload), "data": payload}
        return self._read_tx(op)

    # -- snapshots --------------------------------------------------------

    def create_snapshot(self) -> dict:
        def op(conn):
            geo = self._geometry(conn)
            if conn.execute("SELECT COUNT(*) AS n FROM snapshots").fetchone()["n"]:
                raise StorageError(ERR_SNAP_EXISTS, 409)
            counts = self._counts(conn)
            # After capture every written block is pinned, so the reserve
            # becomes prod_blocks.  Refuse unless free space can carry it;
            # that is what guarantees every production block stays writable
            # while the snapshot is kept.  The snapshot adds no physical
            # block of its own because it shares the production blocks.
            free = geo["capacity"] - counts["used"]
            if free < geo["prod"]:
                raise StorageError(ERR_SNAP_NO_SPACE, 409)
            now = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
            cur = conn.execute(
                "INSERT INTO snapshots(created_at, prod_blocks) VALUES (?, ?)",
                (now, geo["prod"]))
            sid = cur.lastrowid
            for r in conn.execute("SELECT lba, phys_id FROM prod_blocks").fetchall():
                conn.execute(
                    "INSERT INTO snap_blocks(snapshot_id, lba, phys_id) VALUES (?, ?, ?)",
                    (sid, r["lba"], r["phys_id"]))
                conn.execute("UPDATE pool SET refs = refs + 1 WHERE id = ?",
                             (r["phys_id"],))
            return self._summary_locked(conn)
        return self._mutate("snapshot_create", None, None, op)

    def read_snapshot(self, sid: int, lba: int) -> dict:
        def op(conn):
            nonlocal lba
            geo = self._geometry(conn)
            if conn.execute("SELECT 1 FROM snapshots WHERE id = ?",
                            (sid,)).fetchone() is None:
                raise StorageError("快照不存在。", 404)
            lba = self._validate_lba(lba, geo["prod"])
            row = conn.execute(
                """SELECT p.data FROM snap_blocks s JOIN pool p ON p.id = s.phys_id
                   WHERE s.snapshot_id = ? AND s.lba = ?""", (sid, lba)).fetchone()
            payload = bytes(row["data"]) if row else b""
            return {"volume": "snap", "id": sid, "block": lba, "size": len(payload),
                    "data": payload}
        return self._read_tx(op)

    def delete_snapshot(self, sid: int) -> dict:
        def op(conn):
            if conn.execute("SELECT 1 FROM snapshots WHERE id = ?",
                            (sid,)).fetchone() is None:
                raise StorageError(ERR_SNAP_NOT_FOUND, 404)
            for r in conn.execute(
                "SELECT phys_id FROM snap_blocks WHERE snapshot_id = ?", (sid,)
            ).fetchall():
                self._release(conn, r["phys_id"])
            conn.execute("DELETE FROM snap_blocks WHERE snapshot_id = ?", (sid,))
            conn.execute("DELETE FROM snapshots WHERE id = ?", (sid,))
            return self._summary_locked(conn)
        return self._mutate("snapshot_delete", None, sid, op)
