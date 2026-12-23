"""Offline unit tests for ooty_data.core.http against a local HTTP server."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ooty_data.core.http import PoliteClient


def test_resume_and_429_retry(tmp_path: Path) -> None:
    payload = b"0123456789" * 100
    state = {"calls": 0, "range_seen": ""}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            state["calls"] += 1
            if state["calls"] == 1:
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                state["range_seen"] = rng
                start = int(rng.split("=")[1].split("-")[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        dest = tmp_path / "file.bin"
        state_dir = tmp_path / "state"
        parts_dir = state_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        import hashlib

        tag = hashlib.sha1(str(dest).encode("utf-8")).hexdigest()[:12]
        (parts_dir / f"{tag}_file.bin.part").write_bytes(payload[:250])

        client = PoliteClient(backoff_schedule=(0.01, 0.01), max_retries=3)
        res = client.download_file(f"http://127.0.0.1:{port}/x", dest, state_dir=state_dir)
        assert res.ok
        assert dest.read_bytes() == payload
        assert state["calls"] == 2
        assert state["range_seen"] == "bytes=250-"
    finally:
        srv.shutdown()
        srv.server_close()
