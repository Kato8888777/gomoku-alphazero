"""V2 多樣化與平衡開局產生器（消除自由五子棋先手失衡與人類怪招盲區）。"""

from __future__ import annotations

import numpy as np

from gomoku.env.board import GomokuBoard


def generate_diverse_opening(
    board_size: int,
    rng: np.random.Generator,
    min_moves: int = 2,
    max_moves: int = 5,
) -> list[int]:
    """產生一組不重複且涵蓋經典近戰／遠距怪招／白棋平衡陣型的開局動作序列。"""
    if board_size < 9:
        return []
    lo = max(1, int(min_moves))
    hi = max(lo, int(max_moves))
    c = board_size // 2
    style = float(rng.random())

    used: set[int] = set()
    moves: list[int] = []

    def _add(r: int, col: int) -> bool:
        if 0 <= r < board_size and 0 <= col < board_size:
            act = r * board_size + col
            if act not in used:
                used.add(act)
                moves.append(act)
                return True
        return False

    if style < 0.40:
        # 風格 A（40%）：經典中央近身定式（涵蓋直指、斜指、大斜、花月、浦月等 2~5 手變化）
        n_moves = int(rng.integers(lo, hi + 1))
        r0 = c + (0 if rng.random() < 0.65 else int(rng.integers(-1, 2)))
        c0 = c + (0 if rng.random() < 0.65 else int(rng.integers(-1, 2)))
        _add(r0, c0)
        for _ in range(1, n_moves):
            for _attempt in range(30):
                base = moves[int(rng.integers(0, len(moves)))]
                br, bc = divmod(base, board_size)
                nr = br + int(rng.integers(-2, 3))
                nc = bc + int(rng.integers(-2, 3))
                if 2 <= nr < board_size - 2 and 2 <= nc < board_size - 2:
                    if _add(nr, nc):
                        break
    elif style < 0.70:
        # 風格 B（30%）：非對稱／大跳／偏心開局（專攻人類常見怪招與遠距埋伏，消除 OOD 盲區）
        n_moves = int(rng.integers(lo, hi + 1))
        margin = min(3, board_size // 4)
        r0 = int(rng.integers(margin, board_size - margin))
        c0 = int(rng.integers(margin, board_size - margin))
        _add(r0, c0)
        for _ in range(1, n_moves):
            for _attempt in range(30):
                base = moves[int(rng.integers(0, len(moves)))]
                br, bc = divmod(base, board_size)
                nr = br + int(rng.integers(-3, 4))
                nc = bc + int(rng.integers(-3, 4))
                if 1 <= nr < board_size - 1 and 1 <= nc < board_size - 1:
                    if _add(nr, nc):
                        break
    else:
        # 風格 C（30%）：白棋平衡反攻開局（黑棋鬆散外圍、白棋緊湊天元，讓白方大量練習均勢反殺）
        even_choices = [k for k in range(lo, hi + 1) if k % 2 == 0]
        n_moves = even_choices[int(rng.integers(0, len(even_choices)))] if even_choices else lo
        for ply in range(n_moves):
            is_black = ply % 2 == 0
            for _attempt in range(40):
                if is_black:
                    # 黑子落在距離中心 2~4 格的鬆散位置
                    dr = int(rng.integers(-4, 5))
                    dc = int(rng.integers(-4, 5))
                    if max(abs(dr), abs(dc)) < 2:
                        continue
                    nr, nc = c + dr, c + dc
                else:
                    # 白子緊湊落在天元周圍 1 格內，建立強勢防守反擊結構
                    nr = c + int(rng.integers(-1, 2))
                    nc = c + int(rng.integers(-1, 2))
                if 1 <= nr < board_size - 1 and 1 <= nc < board_size - 1:
                    if _add(nr, nc):
                        break

    return moves


def apply_opening(board: GomokuBoard, actions: list[int]) -> None:
    """安全地將開局動作套用至新棋盤（若提前終局則立即停止）。"""
    for act in actions:
        if board.is_terminal:
            break
        board.play(act)
