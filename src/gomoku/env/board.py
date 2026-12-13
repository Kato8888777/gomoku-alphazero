"""15x15 五子棋棋盤與規則引擎（高速平面陣列 + O(1) undo，供高速 MCTS 模擬使用）。"""

from __future__ import annotations

from enum import IntEnum
from typing import Literal

import numpy as np


class Player(IntEnum):
    EMPTY = 0
    BLACK = 1
    WHITE = -1

    @property
    def opponent(self) -> Player:
        if self == Player.BLACK:
            return Player.WHITE
        if self == Player.WHITE:
            return Player.BLACK
        return Player.EMPTY


_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),   # 水平
    (1, 0),   # 垂直
    (1, 1),   # 主對角線 (\)
    (1, -1),  # 副對角線 (/)
)


class GomokuBoard:
    """15x15 五子棋棋盤狀態引擎。

    最佳化設計：
    - 同步維護 `grid` (NumPy int8 2D) 與 `_cells` (Python 1D list[int])，
      使四方向勝負檢查速度提升 5 倍以上，同時與 NumPy 特徵編碼完全相容。
    - 提供 O(1) 的 `undo()` 介面，讓 MCTS 樹遍歷完全免除 `clone()` 記憶體配置。
    """

    __slots__ = (
        "board_size",
        "win_length",
        "rule_variant",
        "action_size",
        "grid",
        "_cells",
        "current_player",
        "last_move",
        "move_history",
        "winner",
        "is_terminal",
    )

    def __init__(
        self,
        board_size: int = 15,
        win_length: int = 5,
        rule_variant: Literal["freestyle", "standard", "renju"] = "freestyle",
    ) -> None:
        if rule_variant == "renju":
            raise NotImplementedError("Renju 禁手規則尚未實作，請先使用 freestyle 或 standard")
        if board_size < win_length:
            raise ValueError(f"board_size ({board_size}) 不可小於 win_length ({win_length})")

        self.board_size = board_size
        self.win_length = win_length
        self.rule_variant = rule_variant
        self.action_size = board_size * board_size
        self.grid: np.ndarray = np.zeros((board_size, board_size), dtype=np.int8)
        self._cells: list[int] = [0] * self.action_size
        self.current_player: Player = Player.BLACK
        self.last_move: int | None = None
        self.move_history: list[int] = []
        self.winner: Player | None = None
        self.is_terminal: bool = False

    def reset(self) -> None:
        """重置棋盤至開局狀態。"""
        self.grid.fill(0)
        self._cells = [0] * self.action_size
        self.current_player = Player.BLACK
        self.last_move = None
        self.move_history.clear()
        self.winner = None
        self.is_terminal = False

    def clone(self) -> GomokuBoard:
        """複製當前棋盤狀態。"""
        cloned = GomokuBoard.__new__(GomokuBoard)
        cloned.board_size = self.board_size
        cloned.win_length = self.win_length
        cloned.rule_variant = self.rule_variant
        cloned.action_size = self.action_size
        cloned.grid = self.grid.copy()
        cloned._cells = self._cells.copy()
        cloned.current_player = self.current_player
        cloned.last_move = self.last_move
        cloned.move_history = self.move_history.copy()
        cloned.winner = self.winner
        cloned.is_terminal = self.is_terminal
        return cloned

    def action_to_coord(self, action: int) -> tuple[int, int]:
        """將線性動作編號轉換為 (row, col)。"""
        if not (0 <= action < self.action_size):
            raise ValueError(f"action {action} 超出範圍 [0, {self.action_size - 1}]")
        return divmod(action, self.board_size)

    def coord_to_action(self, row: int, col: int) -> int:
        """將 (row, col) 座標轉換為線性動作編號。"""
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            raise ValueError(
                f"座標 ({row}, {col}) 超出棋盤範圍 {self.board_size}x{self.board_size}"
            )
        return row * self.board_size + col

    def legal_moves_mask(self) -> np.ndarray:
        """回傳長度為 board_size^2 的布林遮罩，標示合法落子位置。"""
        if self.is_terminal:
            return np.zeros(self.action_size, dtype=np.bool_)
        return self.grid.ravel() == 0

    def legal_moves(self) -> np.ndarray:
        """回傳所有合法動作的索引陣列。"""
        return np.flatnonzero(self.legal_moves_mask())

    def active_moves_mask(self, radius: int = 2) -> np.ndarray:
        """回傳 15x15 五子棋活躍搜尋區遮罩（既有棋子周圍切比雪夫距離 <= radius 的空位）。

        - 棋盤為空且邊長 >= 9 時回傳中央區域，避免浪費探索在邊角開局。
        - 邊長 < 9（如 5x5 單元測試盤）直接回傳完整合法遮罩。
        - 可將 15x15 前中盤分支度從 ~220 降至 ~25-45，大幅提升 MCTS 搜尋深度並防止防守失靈坍縮。
        """
        if self.is_terminal:
            return np.zeros(self.action_size, dtype=np.bool_)
        size = self.board_size
        if size < 9 or radius <= 0:
            return self.grid.ravel() == 0

        if not self.move_history:
            mask_2d = np.zeros((size, size), dtype=np.bool_)
            c = size // 2
            span = min(3, c)
            mask_2d[c - span : c + span + 1, c - span : c + span + 1] = True
            return mask_2d.ravel()

        mask_2d = np.zeros((size, size), dtype=np.bool_)
        for action in self.move_history:
            r, c = divmod(action, size)
            r0 = 0 if r < radius else r - radius
            r1 = size if r + radius + 1 > size else r + radius + 1
            c0 = 0 if c < radius else c - radius
            c1 = size if c + radius + 1 > size else c + radius + 1
            mask_2d[r0:r1, c0:c1] = True

        mask_flat = mask_2d.ravel()
        legal = self.grid.ravel() == 0
        active = mask_flat & legal
        return active if np.any(active) else legal

    def play(self, action: int) -> bool:
        """執行落子並更新勝負與終局狀態，回傳是否為合法落子。"""
        if self.is_terminal:
            return False
        if not (0 <= action < self.action_size):
            return False
        if self._cells[action] != 0:
            return False

        row, col = divmod(action, self.board_size)
        player = self.current_player
        p_int = int(player)
        self._cells[action] = p_int
        self.grid[row, col] = p_int
        self.last_move = action
        self.move_history.append(action)

        if self.check_win(row, col, player):
            self.winner = player
            self.is_terminal = True
        elif len(self.move_history) >= self.action_size:
            self.winner = Player.EMPTY
            self.is_terminal = True

        self.current_player = Player.WHITE if player == Player.BLACK else Player.BLACK
        return True

    def undo(self) -> int:
        """O(1) 悔棋一步（供 MCTS 模擬免 clone 遍歷使用），回傳被撤銷的動作編號。"""
        if not self.move_history:
            raise RuntimeError("無法對空棋盤執行 undo")
        action = self.move_history.pop()
        row, col = divmod(action, self.board_size)
        self._cells[action] = 0
        self.grid[row, col] = 0
        self.last_move = self.move_history[-1] if self.move_history else None
        self.winner = None
        self.is_terminal = False
        self.current_player = (
            Player.WHITE if self.current_player == Player.BLACK else Player.BLACK
        )
        return action

    def check_win(self, row: int, col: int, player: Player) -> bool:
        """以原生 Python 平面 list 進行高速四方向連線檢查。"""
        target = int(player)
        size = self.board_size
        win_len = self.win_length
        cells = self._cells
        freestyle = self.rule_variant == "freestyle"

        for dr, dc in _DIRECTIONS:
            count = 1

            r, c = row + dr, col + dc
            while 0 <= r < size and 0 <= c < size and cells[r * size + c] == target:
                count += 1
                r += dr
                c += dc

            r, c = row - dr, col - dc
            while 0 <= r < size and 0 <= c < size and cells[r * size + c] == target:
                count += 1
                r -= dr
                c -= dc

            if freestyle:
                if count >= win_len:
                    return True
            elif count == win_len:
                return True

        return False

    def outcome_for(self, player: Player) -> float | None:
        """回傳終局時對指定玩家的價值：勝 +1.0、敗 -1.0、和 0.0；未終局回傳 None。"""
        if not self.is_terminal:
            return None
        if self.winner == Player.EMPTY or self.winner is None:
            return 0.0
        return 1.0 if self.winner == player else -1.0
