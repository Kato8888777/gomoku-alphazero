"""終端機人機對弈介面（15x15 座標顯示：A-O × 1-15）。"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from gomoku.config import AppConfig
from gomoku.env.board import GomokuBoard, Player
from gomoku.mcts.search import MCTS
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet

_COL_LABELS = "ABCDEFGHIJKLMNO"


class CLIPlayerApp:
    """簡易文字棋盤渲染與互動輸入，支援與任意 Checkpoint 模型對弈。"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def render(self, board: GomokuBoard) -> str:
        """將 15x15 棋盤渲染為可讀的 Unicode 文字棋盤。"""
        size = board.board_size
        header = "    " + " ".join(_COL_LABELS[:size])
        lines = [header]
        last_coord = (
            divmod(board.last_move, size) if board.last_move is not None else None
        )
        for r in range(size):
            row_label = f"{size - r:>2d} "
            cells: list[str] = []
            for c in range(size):
                v = int(board.grid[r, c])
                is_last = last_coord == (r, c)
                if v == int(Player.BLACK):
                    cells.append("●" if not is_last else "◆")
                elif v == int(Player.WHITE):
                    cells.append("○" if not is_last else "◇")
                else:
                    cells.append("·")
            lines.append(row_label + " " + " ".join(cells))
        return "\n".join(lines)

    @staticmethod
    def parse_coord(text: str, board_size: int) -> tuple[int, int] | None:
        """解析如 `H8` 或 `7 7` 的落子座標輸入。"""
        cleaned = text.strip().upper()
        if not cleaned:
            return None

        # 格式一：H8（A-O 欄位 + 1-15 列號，15 在最上方）
        if cleaned[0].isalpha() and cleaned[1:].isdigit():
            col = _COL_LABELS.find(cleaned[0])
            row_num = int(cleaned[1:])
            row = board_size - row_num
            if 0 <= col < board_size and 0 <= row < board_size:
                return row, col
            return None

        # 格式二：row col（0-indexed）
        parts = cleaned.replace(",", " ").split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            row, col = int(parts[0]), int(parts[1])
            if 0 <= row < board_size and 0 <= col < board_size:
                return row, col
        return None

    def run(
        self,
        checkpoint_path: str | None = None,
        human_plays_black: bool = True,
    ) -> None:
        """啟動人機對弈主迴圈。"""
        model = PolicyValueNet.from_config(self.config.game, self.config.model)
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict)
            print(f"已載入模型權重：{checkpoint_path}")
        else:
            print("未指定或找不到權重檔，將使用隨機初始化模型進行對弈。")

        engine = BatchedInferenceEngine(
            model,
            device=self.config.training.device,
            precision=self.config.training.precision,
        )
        mcts_cfg = copy.deepcopy(self.config.mcts)
        mcts_cfg.inference_batch_size = min(int(mcts_cfg.inference_batch_size), 8)
        mcts = MCTS(
            mcts_cfg,
            engine,
            history_planes=self.config.game.history_planes,
        )
        board = GomokuBoard(
            board_size=self.config.game.board_size,
            win_length=self.config.game.win_length,
            rule_variant=self.config.game.rule_variant,
        )
        human_color = Player.BLACK if human_plays_black else Player.WHITE
        root = None

        print("輸入落子座標（例如 H8 或 7 7），輸入 q 離開。")
        while not board.is_terminal:
            print()
            print(self.render(board))
            if board.current_player == human_color:
                raw = input("你的落子 > ").strip()
                if raw.lower() in ("q", "quit", "exit"):
                    print("已結束對弈。")
                    return
                coord = self.parse_coord(raw, board.board_size)
                if coord is None:
                    print("座標格式無效，請輸入例如 H8 或 7 7。")
                    continue
                action = board.coord_to_action(*coord)
                if not board.play(action):
                    print("該位置已有棋子或不可落子，請重新選擇。")
                    continue
                root = MCTS.advance_root(root, action)
            else:
                print("AI 思考中...")
                action, _, root, decision = mcts.search_tactical(board, root=root)
                r, c = board.action_to_coord(action)
                board.play(action)
                root = MCTS.advance_root(root, action)
                tag_str = f" [{decision.tag}]" if decision.tag else ""
                print(f"AI 落子：{_COL_LABELS[c]}{board.board_size - r} ({r}, {c}){tag_str}")

        print()
        print(self.render(board))
        if board.winner == Player.BLACK:
            print("結果：黑棋勝！")
        elif board.winner == Player.WHITE:
            print("結果：白棋勝！")
        else:
            print("結果：和局！")
