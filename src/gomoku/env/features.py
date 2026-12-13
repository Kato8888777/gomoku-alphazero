"""棋盤特徵編碼（支援零配置預配緩衝區寫入）與 8 倍二面體對稱（D4）資料增強。"""

from __future__ import annotations

import numpy as np

from gomoku.env.board import GomokuBoard, Player


def encode_board_into(
    board: GomokuBoard,
    out: np.ndarray,
    history_planes: int = 4,
) -> None:
    """將棋盤狀態直接寫入預配置的 float32 緩衝區 `out`（形狀 (C, H, W)）。"""
    size = board.board_size
    out.fill(0.0)

    current = int(board.current_player)
    opponent = -current
    grid = board.grid

    out[0] = grid == current
    out[1] = grid == opponent

    if history_planes > 0 and board.move_history:
        recent = board.move_history[-history_planes:]
        for offset, action in enumerate(reversed(recent)):
            row, col = divmod(action, size)
            out[2 + offset, row, col] = 1.0

    if board.current_player == Player.BLACK:
        out[-1].fill(1.0)


def encode_board(board: GomokuBoard, history_planes: int = 4) -> np.ndarray:
    """將棋盤狀態轉換為神經網路輸入張量，形狀為 (C, board_size, board_size)。"""
    if history_planes < 0:
        raise ValueError(f"history_planes 必須 >= 0，收到 {history_planes}")

    size = board.board_size
    num_channels = 2 + history_planes + 1
    planes = np.empty((num_channels, size, size), dtype=np.float32)
    encode_board_into(board, planes, history_planes=history_planes)
    return planes


def augment_symmetries(
    state: np.ndarray,
    policy: np.ndarray,
    board_size: int = 15,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """對 (state, policy) 產生 8 種等價旋轉與鏡像翻轉樣本（D4 對稱群）。"""
    if state.ndim != 3 or state.shape[1] != board_size or state.shape[2] != board_size:
        raise ValueError(
            f"state 形狀應為 (C, {board_size}, {board_size})，實際為 {state.shape}"
        )
    if policy.shape != (board_size * board_size,):
        raise ValueError(
            f"policy 形狀應為 ({board_size * board_size},)，實際為 {policy.shape}"
        )

    policy_2d = policy.reshape(board_size, board_size)
    augmented: list[tuple[np.ndarray, np.ndarray]] = []

    for k in range(4):
        rot_state = np.rot90(state, k=k, axes=(1, 2))
        rot_policy = np.rot90(policy_2d, k=k)

        augmented.append(
            (
                np.ascontiguousarray(rot_state),
                np.ascontiguousarray(rot_policy.ravel()),
            )
        )

        flip_state = np.flip(rot_state, axis=2)
        flip_policy = np.fliplr(rot_policy)
        augmented.append(
            (
                np.ascontiguousarray(flip_state),
                np.ascontiguousarray(flip_policy.ravel()),
            )
        )

    return augmented
