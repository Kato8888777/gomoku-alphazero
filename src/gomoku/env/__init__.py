"""遊戲環境層：15x15 五子棋棋盤狀態與神經網路特徵編碼。"""

from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import augment_symmetries, encode_board

__all__ = ["GomokuBoard", "Player", "encode_board", "augment_symmetries"]
