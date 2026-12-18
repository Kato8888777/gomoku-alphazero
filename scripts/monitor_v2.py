r"""零負擔獨立 V2 即時訓練進度監控網頁伺服器（不干擾訓練程序、不繪製棋盤、純讀取日誌與 GPU）。

使用方式：
    .\.venv\Scripts\python.exe scripts/monitor_v2.py --port 8765
開啟瀏覽器前往 http://127.0.0.1:8765 即可即時檢視訓練曲線、過擬合燈號、RTX 5080 狀態與日誌。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_HTML_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "gomoku"
    / "ui"
    / "web"
    / "static"
    / "monitor_v2.html"
)


def _query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "available": True,
            "util_pct": int(float(parts[0])),
            "mem_used_mb": float(parts[1]),
            "mem_total_mb": float(parts[2]),
            "temp_c": int(float(parts[3])),
            "power_w": round(float(parts[4]), 1),
        }
    except Exception:
        return {"available": False}


def _collect_status(log_dir: Path, ckpt_dir: Path) -> dict[str, Any]:
    metrics_path = log_dir / "training_metrics.jsonl"
    log_path = log_dir / "train_v2.log"
    stop_path = ckpt_dir / "STOP"

    history: list[dict[str, Any]] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    log_tail = ""
    is_running = False
    if log_path.exists():
        raw_bytes = log_path.read_bytes()
        if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw_bytes[:128]:
            decoded = raw_bytes.decode("utf-16", errors="ignore")
        else:
            decoded = raw_bytes.decode("utf-8", errors="ignore")
        raw_lines = decoded.splitlines()
        log_tail = "\n".join(raw_lines[-40:])
        age_s = time.time() - log_path.stat().st_mtime
        is_running = age_s < 180.0

    best_gen = 0
    if ckpt_dir.exists():
        for p in ckpt_dir.glob("best_gen_*.pt"):
            try:
                gen_num = int(p.stem.split("_")[-1])
                if gen_num > best_gen:
                    best_gen = gen_num
            except ValueError:
                pass

    latest = history[-1] if history else {}
    current_iter = int(latest.get("iteration", 0))
    for line in reversed(log_tail.splitlines()):
        if line.startswith("=== Iter "):
            try:
                parsed = int(line.split()[2])
                if parsed > current_iter:
                    current_iter = parsed
            except (IndexError, ValueError):
                pass
            break

    last_arena = None
    last_benchmark = None
    for rec in reversed(history):
        if last_arena is None and "arena" in rec:
            last_arena = {"iteration": rec["iteration"], **rec["arena"]}
        if last_benchmark is None and "benchmark" in rec:
            last_benchmark = {"iteration": rec["iteration"], **rec["benchmark"]}
        if last_arena is not None and last_benchmark is not None:
            break

    return {
        "server_time": time.strftime("%H:%M:%S"),
        "is_running": is_running,
        "stop_file_exists": stop_path.exists(),
        "current_iter": current_iter,
        "best_generation": best_gen,
        "latest": latest,
        "last_arena": last_arena,
        "last_benchmark": last_benchmark,
        "history": history[-400:],
        "log_tail": log_tail,
        "gpu": _query_gpu(),
    }


def make_handler(log_dir: Path, ckpt_dir: Path) -> type[BaseHTTPRequestHandler]:
    class MonitorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = _HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/status":
                self._send_json(_collect_status(log_dir, ckpt_dir))
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/stop":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                data = {}
            stop_path = ckpt_dir / "STOP"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            if data.get("action") == "clear":
                if stop_path.exists():
                    stop_path.unlink()
            else:
                stop_path.write_text("stop requested via monitor UI\n", encoding="utf-8")
            self._send_json({"ok": True, "stop_file_exists": stop_path.exists()})

    return MonitorHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone V2 Gomoku Training Monitor")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log-dir", type=Path, default=Path("logs_v2"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints_v2"))
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.log_dir, args.ckpt_dir))
    print(f"V2 即時訓練監控網頁已啟動：http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
