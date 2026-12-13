"""客觀評測指定模型權重在 15x15 五子棋的戰術題庫與對戰勝率。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gomoku.config import load_config
from gomoku.eval.benchmark import evaluate_model_strength
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Gomoku model strength")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="模型權重路徑（不填則測隨機模型）"
    )
    parser.add_argument("--sims", type=int, default=200, help="評測用 MCTS 模擬次數")
    parser.add_argument("--random-games", type=int, default=6)
    parser.add_argument("--heuristic-games", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model = PolicyValueNet.from_config(cfg.game, cfg.model)

    if args.checkpoint is not None and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        label = str(args.checkpoint)
    else:
        label = "RandomInit"

    engine = BatchedInferenceEngine(
        model,
        device=cfg.training.device,
        precision=cfg.training.precision,
    )
    res = evaluate_model_strength(
        engine,
        history_planes=cfg.game.history_planes,
        puzzle_sims=args.sims,
        match_sims=args.sims,
        random_games=args.random_games,
        heuristic_games=args.heuristic_games,
    )

    print(f"=== Benchmark: {label} (MCTS {args.sims} sims) ===")
    print(
        f"戰術題庫：Policy 直覺 {res.policy_puzzle_hits}/{res.total_puzzles} | "
        f"MCTS 搜尋 {res.mcts_puzzle_hits}/{res.total_puzzles} | 分類={res.puzzle_details}"
    )
    print(
        f"對 RandomBot：{res.vs_random_wins}勝/{res.vs_random_losses}負/{res.vs_random_draws}和 "
        f"({res.vs_random_win_rate:.1%})"
    )
    print(
        f"對 HeuristicBot：{res.vs_heuristic_wins}勝/{res.vs_heuristic_losses}負/"
        f"{res.vs_heuristic_draws}和 ({res.vs_heuristic_win_rate:.1%})"
    )


if __name__ == "__main__":
    main()
