"""客觀棋力評測模組：五子棋戰術題庫與強啟發式對手。"""

from gomoku.eval.benchmark import (
    BenchmarkSummary,
    HeuristicBot,
    RandomBot,
    TacticalPuzzle,
    build_tactical_puzzles,
    evaluate_model_strength,
)

__all__ = [
    "BenchmarkSummary",
    "HeuristicBot",
    "RandomBot",
    "TacticalPuzzle",
    "build_tactical_puzzles",
    "evaluate_model_strength",
]
