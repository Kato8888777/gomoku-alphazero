"""啟動 15x15 五子棋滑鼠互動人機對弈網頁介面。

範例用法：
    uv run python scripts/play_web.py --checkpoint checkpoints/best.pt
    uv run python scripts/play_web.py --checkpoint checkpoints/best.pt --sims 600 --port 8766
"""

from __future__ import annotations

import argparse
import time
import webbrowser
from pathlib import Path

from gomoku.config import load_config
from gomoku.ui.web.play_server import WebPlayServer, WebPlaySession


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Web UI to play 15x15 Gomoku against AI")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best.pt"),
        help="AI 模型權重檔路徑（預設 checkpoints/best.pt）",
    )
    parser.add_argument("--sims", type=int, default=400, help="預設 MCTS 模擬次數")
    parser.add_argument("--white", action="store_true", help="預設人類執白後手")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="伺服器監聽位址")
    parser.add_argument("--port", type=int, default=8766, help="伺服器埠號（預設 8766）")
    parser.add_argument("--no-open", action="store_true", help="啟動後不要自動開啟系統瀏覽器")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    ckpt_path = args.checkpoint if args.checkpoint.exists() else None

    session = WebPlaySession(config, checkpoint_path=ckpt_path, default_sims=args.sims)
    if args.white:
        session.new_game(human_color="white", sims=args.sims)

    server = WebPlayServer(session, host=args.host, port=args.port)
    url = server.start()

    ckpt = session.checkpoint_info
    gen_str = f"Best Gen #{ckpt['generation']}" if ckpt["generation"] is not None else ckpt["name"]
    print(f"已載入模型：{gen_str} ({ckpt['name']}) | 裝置：{ckpt['device']} ({ckpt['precision']})")
    print(f"15x15 五子棋對弈網頁已啟動：{url}", flush=True)
    print("按 Ctrl+C 可關閉伺服器。", flush=True)

    if not args.no_open:
        webbrowser.open(url)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n正在關閉對弈網頁伺服器...", flush=True)
    finally:
        server.stop()


if __name__ == "__main__":
    main()
