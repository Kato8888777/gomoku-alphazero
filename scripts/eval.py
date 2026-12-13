"""兩個模型 Checkpoint 之間對戰評測的入口腳本。

範例用法：
    uv run python scripts/eval.py --config configs/default.yaml \
        --candidate checkpoints/latest.pt --best checkpoints/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gomoku.config import load_config
from gomoku.model.network import PolicyValueNet
from gomoku.training.arena import Arena


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate two Gomoku model checkpoints")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--candidate", type=Path, required=True, help="候選模型權重路徑")
    parser.add_argument("--best", type=Path, required=True, help="基準最佳模型權重路徑")
    parser.add_argument("--games", type=int, default=None, help="覆寫評測局數")
    return parser.parse_args()


def _load_model(path: Path, config_path: Path) -> PolicyValueNet:
    cfg = load_config(config_path)
    model = PolicyValueNet.from_config(cfg.game, cfg.model)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    return model


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    cand_model = _load_model(args.candidate, args.config)
    best_model = _load_model(args.best, args.config)

    arena = Arena(config)
    result = arena.evaluate(cand_model, best_model, num_games=args.games)
    print(
        f"評測結果：{args.candidate.name} vs {args.best.name} -> "
        f"{result.candidate_wins} 勝 / {result.best_wins} 負 / {result.draws} 和 "
        f"（候選勝率 {result.candidate_win_rate:.1%}）"
    )


if __name__ == "__main__":
    main()
