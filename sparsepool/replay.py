"""What-if capacity replay for the sparse block pool.

The on-call operator can propose a different physical-pool capacity and ask
which of the recorded decisions would have changed.  Replay never touches
the live pool: it rebuilds an independent, purely in-memory pool from the
persisted operation log and applies the same volume sizes and block-pool
rules (headroom, production reserve, copy-on-write snapshot) in the same
order the real pool saw them.

Because the first ``LOG_LIMIT`` decisions are retained and nothing later is
logged, the replayed pool starts empty and the recorded sequence is the
complete history up to that point.  Running the replay at the *current*
capacity is therefore expected to reproduce every recorded verdict and
every recorded (used, reserve) pair; any mismatch is surfaced as a baseline
warning rather than hidden.
"""

from __future__ import annotations

import copy

import store
from store import (ERR_GUARD, ERR_LBA_RANGE, ERR_SNAP_EXISTS,
                   ERR_SNAP_NO_SPACE, ERR_SNAP_NOT_FOUND,
                   ERR_TEST_EATS_RESERVE, ERR_TEST_NO_HEADROOM,
                   LOG_LIMIT, MAX_BLOCKS, StorageError)

OP_LABELS = {
    "prod_write": "生产卷写入",
    "test_write": "测试卷写入",
    "snapshot_create": "创建快照",
    "snapshot_delete": "删除快照",
}


class ReplayPool:
    """In-memory twin of ``Store`` implementing the same decision rules.

    Physical blocks are modelled as reusable tokens: ``next_token`` hands
    out a fresh id when no free token exists, mirroring ``Store._alloc``'s
    "reuse a refs==0 row, else insert" behaviour.  Only the accounting that
    drives accept/refuse decisions is modelled; stored bytes are irrelevant
    to those decisions.
    """

    def __init__(self, capacity: int, prod_blocks: int, test_blocks: int):
        self.capacity = capacity
        self.prod_blocks = prod_blocks
        self.test_blocks = test_blocks
        self.prod: dict[int, int] = {}      # lba -> physical token
        self.test: dict[int, int] = {}
        self.snap: dict[int, int] | None = None
        self.token_refs: dict[int, int] = {}
        self.free_tokens: list[int] = []
        self.next_token = 0

    # -- accounting -------------------------------------------------------

    @property
    def used(self) -> int:
        return sum(1 for r in self.token_refs.values() if r > 0)

    @property
    def pinned(self) -> int:
        if self.snap is None:
            return 0
        return sum(1 for lba, phys in self.prod.items()
                   if self.snap.get(lba) == phys)

    @property
    def reserve(self) -> int:
        return (self.prod_blocks - len(self.prod)) + self.pinned

    # -- block-pool primitives -------------------------------------------

    def _alloc(self) -> int:
        if self.free_tokens:
            token = self.free_tokens.pop(0)
            self.token_refs[token] = 1
            return token
        token = self.next_token
        self.next_token += 1
        self.token_refs[token] = 1
        return token

    def _release(self, token: int) -> None:
        self.token_refs[token] -= 1
        if self.token_refs[token] == 0:
            self.free_tokens.append(token)

    def _refs(self, token: int) -> int:
        return self.token_refs.get(token, 0)

    def _apply(self, rows: dict, lba: int):
        """Twin of Store._apply; returns True if a fresh block was taken."""
        if lba in rows and self._refs(rows[lba]) == 1:
            return False                       # sole owner: rewrite in place
        old = rows.get(lba)
        token = self._alloc()
        rows[lba] = token
        if old is not None:
            self._release(old)
        return True

    def _guard(self) -> None:
        free = self.capacity - self.used
        if self.used > self.capacity or free < self.reserve:
            raise StorageError(ERR_GUARD, 409)

    # -- operations (each returns None on accept, raises on refusal) -----

    def write_prod(self, lba: int) -> None:
        if not 0 <= lba < self.prod_blocks:
            raise StorageError(ERR_LBA_RANGE.format(upper=self.prod_blocks - 1), 400)
        self._apply(self.prod, lba)
        self._guard()

    def write_test(self, lba: int) -> None:
        if not 0 <= lba < self.test_blocks:
            raise StorageError(ERR_LBA_RANGE.format(upper=self.test_blocks - 1), 400)
        if lba not in self.test:
            headroom = self.capacity - self.used - self.reserve
            if headroom < 1:
                raise StorageError(
                    ERR_TEST_NO_HEADROOM if headroom <= 0
                    else ERR_TEST_EATS_RESERVE, 409)
        self._apply(self.test, lba)
        self._guard()

    def create_snapshot(self) -> None:
        if self.snap is not None:
            raise StorageError(ERR_SNAP_EXISTS, 409)
        free = self.capacity - self.used
        if free < self.prod_blocks:
            raise StorageError(ERR_SNAP_NO_SPACE, 409)
        self.snap = dict(self.prod)
        for phys in self.snap.values():
            self.token_refs[phys] += 1

    def delete_snapshot(self) -> None:
        if self.snap is None:
            raise StorageError(ERR_SNAP_NOT_FOUND, 404)
        for phys in self.snap.values():
            self._release(phys)
        self.snap = None

    def step(self, row: dict) -> None:
        op, lba = row["op_type"], row["lba"]
        if op == "prod_write":
            self.write_prod(lba)
        elif op == "test_write":
            self.write_test(lba)
        elif op == "snapshot_create":
            self.create_snapshot()
        elif op == "snapshot_delete":
            self.delete_snapshot()
        else:
            raise StorageError(f"未知操作类型：{op}", 400)


def _run(pool: ReplayPool, log_rows: list[dict]) -> list[dict]:
    out = []
    for row in log_rows:
        snapshot = copy.deepcopy(pool.__dict__)
        try:
            pool.step(row)
        except StorageError as exc:
            pool.__dict__.clear()
            pool.__dict__.update(snapshot)     # refused op changes nothing
            accepted, reason = False, exc.message
        else:
            accepted, reason = True, None
        out.append({
            "seq": row["seq"],
            "op_type": row["op_type"],
            "op_label": OP_LABELS.get(row["op_type"], row["op_type"]),
            "volume": row["volume"],
            "lba": row["lba"],
            "accepted": accepted,
            "reason": reason,
            "used": pool.used,
            "reserve": pool.reserve,
            "record_accepted": bool(row["accepted"]),
            "record_reason": row["reason"],
            "record_used": row["used"],
            "record_reserve": row["reserve"],
            "created_at": row["created_at"],
        })
    return out


def replay_capacity(s: "store.Store", candidate: int) -> dict:
    """Replay the recorded decisions against ``candidate`` physical blocks.

    The live volume sizes and block-pool rules are reused; only the pool
    capacity differs.  The live store keeps serving reads and writes while
    this runs because nothing here opens a write transaction on it.
    """
    geo = s.summary()
    if geo is None:
        raise StorageError("块池尚未初始化，暂无操作记录可复盘。", 400)
    if not isinstance(candidate, int) or isinstance(candidate, bool) \
            or candidate < 1 or candidate > MAX_BLOCKS:
        raise StorageError(f"备选池容量必须是 1–{MAX_BLOCKS} 之间的整数。", 400)
    if candidate < geo["prod_blocks"]:
        raise StorageError(
            f"备选池容量必须不小于生产卷逻辑块数（{geo['prod_blocks']}），"
            "否则无法保证生产卷每块都能写入。", 400)

    log_rows = s.recent_log()

    # Baseline: rerun at the real capacity.  Every verdict and accounting
    # pair must match the persisted record — this proves the replay engine
    # is faithful before any alternative capacity is trusted.
    baseline = ReplayPool(geo["capacity_blocks"], geo["prod_blocks"],
                          geo["test_blocks"])
    baseline_rows = _run(baseline, log_rows)
    mismatches = [
        r["seq"] for r in baseline_rows
        if r["accepted"] != r["record_accepted"]
        or r["reason"] != r["record_reason"]
        or r["used"] != r["record_used"]
        or r["reserve"] != r["record_reserve"]
    ]

    alt = ReplayPool(candidate, geo["prod_blocks"], geo["test_blocks"])
    rows = _run(alt, log_rows)

    first_change = None
    for r in rows:
        if r["accepted"] != r["record_accepted"] \
                or r["reason"] != r["record_reason"]:
            first_change = r["seq"]
            break

    return {
        "candidate_capacity": candidate,
        "current_capacity": geo["capacity_blocks"],
        "prod_blocks": geo["prod_blocks"],
        "test_blocks": geo["test_blocks"],
        "replayed_count": len(rows),
        "log_limit": LOG_LIMIT,
        "baseline_mismatches": mismatches,
        "first_change_seq": first_change,
        "rows": rows,
    }
