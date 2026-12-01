"""End-to-end tests through the Flask routes, including a real HTTP server.

Run:  python3 -m unittest tests.test_app -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler
from wsgiref.simple_server import WSGIRequestHandler, make_server

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import create_app  # noqa: E402


class _QuietHandler(WSGIRequestHandler):
    def log_message(self, *args):  # silence test server output
        pass


def _post(port: int, path: str, data: dict) -> tuple[int, str]:
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body,
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


class RoutesWithClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(os.path.join(self.tmp.name, "app.db"))
        self.app.config["TESTING"] = True
        self.c = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def setup_pool(self, cap=10, prod=4, test=4):
        r = self.c.post("/setup", data={"capacity": cap, "prod_blocks": prod,
                                        "test_blocks": test})
        self.assertEqual(r.status_code, 302)

    def test_index_before_setup(self):
        body = self.c.get("/").data.decode()
        self.assertIn("开场", body)
        self.assertNotIn("可再分给测试卷", body)

    def test_setup_rejects_capacity_below_prod(self):
        r = self.c.post("/setup", data={"capacity": 2, "prod_blocks": 4,
                                        "test_blocks": 4})
        self.assertEqual(r.status_code, 400)
        self.assertIn("池容量必须不小于", r.data.decode())

    def test_write_read_roundtrip(self):
        self.setup_pool()
        self.c.post("/prod/write", data={"block": 2, "data": "hello 世界"})
        body = self.c.post("/prod/read", data={"block": 2}).data.decode()
        self.assertIn("hello 世界", body)
        self.assertIn("字节数：", body)

    def test_unwritten_reads_zero(self):
        self.setup_pool()
        body = self.c.post("/prod/read", data={"block": 3}).data.decode()
        self.assertIn("字节数：0", body)

    def test_snapshot_flow(self):
        self.setup_pool()
        self.c.post("/prod/write", data={"block": 0, "data": "old"})
        self.assertEqual(self.c.post("/snapshot").status_code, 302)
        self.c.post("/prod/write", data={"block": 0, "data": "new"})
        body = self.c.post("/snapshot/1/read", data={"block": 0}).data.decode()
        self.assertIn("old", body)
        self.assertNotIn(">new<", body)

    def test_snapshot_delete(self):
        self.setup_pool()
        self.c.post("/snapshot")
        self.assertEqual(self.c.post("/snapshot/1/delete").status_code, 302)
        body = self.c.get("/").data.decode()
        self.assertIn("尚无快照", body)

    def test_validation_errors(self):
        self.setup_pool()
        self.assertEqual(self.c.post("/prod/write",
                                     data={"block": 99, "data": "x"}).status_code, 400)
        self.assertEqual(self.c.post("/prod/write",
                                     data={"block": 0, "data": ""}).status_code, 400)
        self.assertEqual(self.c.post("/prod/write",
                                     data={"block": "abc", "data": "x"}).status_code, 400)
        self.assertEqual(self.c.post("/snapshot/999/read",
                                     data={"block": 0}).status_code, 404)
        big = "x" * 4097
        self.assertEqual(self.c.post("/prod/write",
                                     data={"block": 0, "data": big}).status_code, 400)

    def test_refusal_keeps_page_state(self):
        self.setup_pool(cap=6, prod=4, test=4)
        self.c.post("/test/write", data={"block": 0, "data": "a"})
        self.c.post("/test/write", data={"block": 1, "data": "b"})
        body = self.c.post("/test/write", data={"block": 2, "data": "c"}).data.decode()
        self.assertIn("余量为零", body)
        # Existing data is untouched; reading it back still shows "a".
        r = self.c.post("/test/read", data={"block": 0})
        self.assertIn("字节数：1", r.data.decode())
        self.assertIn("a", r.data.decode().split("字节数：1")[1])

    def test_healthz(self):
        self.assertEqual(self.c.get("/healthz").get_json(), {"ok": True})


class RealHTTP(unittest.TestCase):
    """Serve the real app over HTTP and hammer it concurrently."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(os.path.join(self.tmp.name, "http.db"))
        self.server = make_server("127.0.0.1", 0, self.app,
                                  handler_class=_QuietHandler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def test_concurrent_snapshot_and_test_writes_over_http(self):
        # urllib follows the 302 redirect, so a successful POST lands as 200.
        status, _ = _post(self.port, "/setup",
                          {"capacity": 12, "prod_blocks": 5, "test_blocks": 6})
        self.assertEqual(status, 200)
        for i in range(5):
            _post(self.port, "/prod/write", {"block": i, "data": f"orig{i}"})

        def snapshot_call(_):
            return _post(self.port, "/snapshot", {})[0]

        def test_write(i):
            return _post(self.port, "/test/write",
                         {"block": i % 6, "data": f"t{i}"})[0]

        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(snapshot_call, i) for i in range(4)]
            futures += [pool.submit(test_write, i) for i in range(40)]
            codes = [f.result() for f in futures]

        # 200 = accepted (redirect followed), 409 = refused. Nothing else.
        self.assertTrue(set(codes) <= {200, 409}, f"unexpected codes: {set(codes)}")

        # Whatever happened, the accounting page must parse and respect reserve.
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=15) as r:
            page = r.read().decode()
        self.assertIn("可再分给测试卷", page)
        self.assertNotIn("Traceback", page)

        # All production blocks remain writable, and if a snapshot exists it
        # still returns the original bytes.
        store = self.app.extensions["store"]
        for i in range(5):
            _post(self.port, "/prod/write", {"block": i, "data": f"final{i}"})
        d = store.summary()
        self.assertGreaterEqual(d["free_blocks"], d["reserved_blocks"])
        if d["snapshots"]:
            for i in range(5):
                self.assertEqual(store.read_snapshot(1, i)["data"], f"orig{i}".encode())


if __name__ == "__main__":
    unittest.main()
