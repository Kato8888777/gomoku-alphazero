"""零外部依賴的即時訓練監控網頁伺服器（ThreadingHTTPServer + SSE）。"""

from __future__ import annotations

import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gomoku.ui.monitor import TrainingMonitor

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class WebDashboardServer:
    """在背景執行緒提供即時訓練監控網頁與 Server-Sent Events 串流。"""

    def __init__(
        self,
        monitor: TrainingMonitor,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.monitor = monitor
        self.host = host
        self.requested_port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self.requested_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> str:
        """啟動背景 HTTP 伺服器並回傳可瀏覽的網址。"""
        if self._server is not None:
            return self.url

        self._stop_event.clear()
        monitor = self.monitor
        stop_event = self._stop_event
        index_html_bytes = (_STATIC_DIR / "index.html").read_bytes()

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # 避免存取紀錄洗版干擾終端機訓練進度
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send_bytes(index_html_bytes, "text/html; charset=utf-8")
                elif path == "/api/state":
                    payload = monitor.snapshot_json().encode("utf-8")
                    self._send_bytes(payload, "application/json; charset=utf-8")
                elif path == "/api/events":
                    self._handle_sse()
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def _send_bytes(self, body: bytes, content_type: str) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _handle_sse(self) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                last_version = -1
                last_heartbeat = time.monotonic()

                try:
                    while not stop_event.is_set():
                        current_version = monitor.version
                        now = time.monotonic()
                        if current_version != last_version:
                            data = monitor.snapshot_json()
                            chunk = f"data: {data}\n\n".encode()
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            last_version = current_version
                            last_heartbeat = now
                        elif now - last_heartbeat >= 5.0:
                            self.wfile.write(b": heartbeat\n\n")
                            self.wfile.flush()
                            last_heartbeat = now

                        time.sleep(0.5)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

        self._server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="gomoku-web-dashboard",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        """關閉網頁伺服器並釋放連接埠。"""
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> WebDashboardServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
