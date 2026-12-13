"""載入訓練後模型進行人機對弈的入口腳本。

範例用法：
    python scripts/play.py --config configs/default.yaml --checkpoint checkpoints/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gomoku.config import load_config
from gomoku.ui.cli import CLIPlayerApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play 15x15 Gomoku against AI")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="AI 模型權重檔路徑")
    parser.add_argument("--white", action="store_true", help="人類執白後手（預設執黑先手）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    app = CLIPlayerApp(config)
    app.run(
        checkpoint_path=str(args.checkpoint) if args.checkpoint else None,
        human_plays_black=not args.white,
    )


if __name__ == "__main__":
    main()
