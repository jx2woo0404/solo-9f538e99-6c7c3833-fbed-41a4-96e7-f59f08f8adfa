"""Flask front end for the sparse-provisioning / snapshot drill."""

from __future__ import annotations

import os

from flask import (Flask, flash, get_flashed_messages, redirect,
                   render_template, request, url_for)

from store import BLOCK_SIZE, StorageError, Store
from replay import replay_capacity


def create_app(db_path: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "sparsepool-drill")
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    store = Store(db_path or os.environ.get("SPARSEPOOL_DB")
                  or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "sparsepool.db"))
    store.init_db()
    app.extensions["store"] = store

    # -- helpers ----------------------------------------------------------

    def parse_int(name: str, what: str) -> int:
        raw = request.form.get(name, "")
        if not raw.strip():
            raise StorageError(f"请填写{what}。", 400)
        try:
            return int(raw)
        except ValueError:
            raise StorageError(f"{what}必须是整数。", 400) from None

    def parse_block() -> int:
        return parse_int("block", "块号")

    def parse_data() -> bytes:
        text = request.form.get("data", "")
        if not text:
            raise StorageError("内容不能为空。", 400)
        payload = text.encode("utf-8")
        if len(payload) > BLOCK_SIZE:
            raise StorageError(f"内容超过 {BLOCK_SIZE} 字节的逻辑块大小。", 400)
        return payload

    def render_page(status: int = 200, reads: dict | None = None):
        summary = store.summary()
        last_read = dict(app.config.get("READS", {})) if reads is None else reads
        return render_template(
            "index.html",
            state={"pool": summary, "summary": summary, "reads": last_read},
            replay=app.config.get("REPLAY"),
            op_log=store.recent_log() if summary else [],
            flashes=[(m, c == "error")
                     for c, m in get_flashed_messages(with_categories=True)],
        ), status

    def fail(exc: StorageError):
        flash(exc.message, "error")
        return render_page(exc.status)

    def write_action(action, success: str):
        try:
            action()
        except StorageError as exc:
            return fail(exc)
        flash(success, "ok")
        return redirect(url_for("index"))

    def read_action(kind: str, action):
        try:
            result = action()
        except StorageError as exc:
            return fail(exc)
        reads = dict(app.config.get("READS", {}))
        reads[kind] = {
            "block": result["block"],
            "size": result["size"],
            "text": result["data"].decode("utf-8", "replace"),
            "id": result.get("id"),
        }
        app.config["READS"] = reads
        return render_page(reads=reads)

    # -- routes -----------------------------------------------------------

    @app.get("/")
    def index():
        if not store.is_configured():
            app.config["READS"] = {}
        return render_page()

    @app.post("/replay")
    def replay():
        try:
            capacity = parse_int("capacity", "备选池容量")
            result = replay_capacity(store, capacity)
        except StorageError as exc:
            return fail(exc)
        app.config["REPLAY"] = result
        if result["first_change_seq"] is None:
            flash("复盘完成：记录中的每笔判定都与原池一致，没有发生变化的操作。", "ok")
        else:
            flash(
                f"复盘完成：第 {result['first_change_seq']} 笔操作的成败或拒绝原因首先发生变化。",
                "ok")
        return render_page()

    @app.post("/setup")
    def setup():
        try:
            capacity = parse_int("capacity", "池容量")
            prod = parse_int("prod_blocks", "生产卷逻辑块数")
            test = parse_int("test_blocks", "测试卷逻辑块数")
        except StorageError as exc:
            return fail(exc)
        return write_action(lambda: store.setup(capacity, prod, test), "块池已初始化。")

    @app.post("/prod/write")
    def prod_write():
        try:
            block, payload = parse_block(), parse_data()
        except StorageError as exc:
            return fail(exc)
        return write_action(lambda: store.write_prod(block, payload),
                            f"生产卷块 {block} 已写入。")

    @app.post("/prod/read")
    def prod_read():
        try:
            block = parse_block()
        except StorageError as exc:
            return fail(exc)
        return read_action("prod", lambda: store.read_prod(block))

    @app.post("/test/write")
    def test_write():
        try:
            block, payload = parse_block(), parse_data()
        except StorageError as exc:
            return fail(exc)
        return write_action(lambda: store.write_test(block, payload),
                            f"测试卷块 {block} 已写入。")

    @app.post("/test/read")
    def test_read():
        try:
            block = parse_block()
        except StorageError as exc:
            return fail(exc)
        return read_action("test", lambda: store.read_test(block))

    @app.post("/snapshot")
    def snapshot_create():
        return write_action(store.create_snapshot, "只读快照已创建。")

    @app.post("/snapshot/<int:sid>/read")
    def snapshot_read(sid: int):
        try:
            block = parse_block()
        except StorageError as exc:
            return fail(exc)
        return read_action("snap", lambda: store.read_snapshot(sid, block))

    @app.post("/snapshot/<int:sid>/delete")
    def snapshot_delete(sid: int):
        return write_action(lambda: store.delete_snapshot(sid), "快照已删除。")

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    return app


app = create_app()   # WSGI entry point for gunicorn: app:app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
