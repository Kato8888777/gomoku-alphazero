"""15x15 棋盤規則、勝負判定、特徵編碼與 8 倍對稱增強單元測試。"""

from __future__ import annotations

import numpy as np
import pytest

from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import augment_symmetries, encode_board


def _play_sequence(board: GomokuBoard, coords: list[tuple[int, int]]) -> None:
    for row, col in coords:
        ok = board.play(board.coord_to_action(row, col))
        assert ok, f"合法落子失敗：({row}, {col})"


def test_initial_state() -> None:
    board = GomokuBoard(board_size=15)
    assert board.board_size == 15
    assert board.action_size == 225
    assert board.current_player == Player.BLACK
    assert not board.is_terminal
    assert board.winner is None
    assert board.outcome_for(Player.BLACK) is None
    assert int(board.legal_moves_mask().sum()) == 225


@pytest.mark.parametrize(
    "black_line",
    [
        [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)],  # 水平
        [(2, 7), (3, 7), (4, 7), (5, 7), (6, 7)],  # 垂直
        [(3, 3), (4, 4), (5, 5), (6, 6), (7, 7)],  # 主對角線 (\)
        [(10, 4), (9, 5), (8, 6), (7, 7), (6, 8)],  # 副對角線 (/)
    ],
)
def test_four_direction_wins(black_line: list[tuple[int, int]]) -> None:
    board = GomokuBoard(board_size=15, rule_variant="freestyle")
    white_dummy = [(0, 0), (0, 1), (0, 2), (0, 3)]

    moves: list[tuple[int, int]] = []
    for i, b_pos in enumerate(black_line):
        moves.append(b_pos)
        if i < len(white_dummy):
            moves.append(white_dummy[i])

    _play_sequence(board, moves)
    assert board.is_terminal
    assert board.winner == Player.BLACK
    assert board.outcome_for(Player.BLACK) == 1.0
    assert board.outcome_for(Player.WHITE) == -1.0
    assert int(board.legal_moves_mask().sum()) == 0


def test_overline_freestyle_vs_standard() -> None:
    # 建構 6 連（左右各 3 顆與 2 顆，中間補一顆變成 6 連）
    def build_six_in_a_row(variant: str) -> GomokuBoard:
        b = GomokuBoard(board_size=15, win_length=5, rule_variant=variant)  # type: ignore[arg-type]
        moves = [
            (7, 2), (0, 0),
            (7, 3), (0, 2),
            (7, 4), (0, 4),
            (7, 6), (0, 6),
            (7, 7), (0, 8),
            (7, 5),  # 落在此處一口氣形成 6 連 (7,2..7)
        ]
        _play_sequence(b, moves)
        return b

    freestyle_board = build_six_in_a_row("freestyle")
    assert freestyle_board.is_terminal
    assert freestyle_board.winner == Player.BLACK

    standard_board = build_six_in_a_row("standard")
    assert not standard_board.is_terminal
    assert standard_board.winner is None


def test_illegal_moves_and_clone_reset() -> None:
    board = GomokuBoard(board_size=15)
    center = board.coord_to_action(7, 7)

    assert board.play(center)
    assert not board.play(center)  # 重複落子
    assert not board.play(-1)      # 越界
    assert not board.play(225)     # 越界

    cloned = board.clone()
    assert cloned.play(board.coord_to_action(7, 8))
    assert board.grid[7, 8] == Player.EMPTY  # 原本棋盤不受影響

    board.reset()
    assert board.current_player == Player.BLACK
    assert board.last_move is None
    assert len(board.move_history) == 0
    assert int(board.legal_moves_mask().sum()) == 225


def test_draw_when_board_full() -> None:
    # 3x3、win_length=3 和局盤面
    board = GomokuBoard(board_size=3, win_length=3)
    draw_moves = [
        (0, 0), (0, 1),
        (0, 2), (1, 1),
        (1, 0), (1, 2),
        (2, 1), (2, 0),
        (2, 2),
    ]
    _play_sequence(board, draw_moves)
    assert board.is_terminal
    assert board.winner == Player.EMPTY
    assert board.outcome_for(Player.BLACK) == 0.0
    assert board.outcome_for(Player.WHITE) == 0.0


def test_encode_board_canonical_and_history() -> None:
    board = GomokuBoard(board_size=15)
    _play_sequence(board, [(7, 7), (7, 8), (6, 7)])  # B(7,7), W(7,8), B(6,7) -> 輪到 WHITE

    encoded = encode_board(board, history_planes=4)
    assert encoded.shape == (7, 15, 15)
    assert encoded.dtype == np.float32

    # 輪到 WHITE：Plane 0 = WHITE, Plane 1 = BLACK
    assert encoded[0, 7, 8] == 1.0
    assert encoded[0].sum() == 1.0
    assert encoded[1, 7, 7] == 1.0
    assert encoded[1, 6, 7] == 1.0
    assert encoded[1].sum() == 2.0

    # Plane 2 為最後一手 (6,7)，Plane 3 為 (7,8)，Plane 4 為 (7,7)，Plane 5 全 0
    assert encoded[2, 6, 7] == 1.0
    assert encoded[3, 7, 8] == 1.0
    assert encoded[4, 7, 7] == 1.0
    assert encoded[5].sum() == 0.0

    # 輪到白子，最後一個顏色平面全為 0
    assert encoded[-1].sum() == 0.0


def test_symmetry_augmentation_aligns_state_and_policy() -> None:
    board = GomokuBoard(board_size=15)
    target_row, target_col = 2, 5
    board.play(board.coord_to_action(target_row, target_col))

    state = encode_board(board, history_planes=4)
    policy = np.zeros(225, dtype=np.float32)
    policy[board.coord_to_action(target_row, target_col)] = 1.0

    augmented = augment_symmetries(state, policy, board_size=15)
    assert len(augmented) == 8

    seen_positions: set[tuple[int, int]] = set()
    for aug_state, aug_policy in augmented:
        assert aug_state.flags["C_CONTIGUOUS"]
        assert aug_policy.flags["C_CONTIGUOUS"]
        assert np.isclose(aug_policy.sum(), 1.0)

        # Plane 1（對手＝剛落子的黑棋）的位置必須與 aug_policy 的峰值完全對齊
        stone_coords = np.argwhere(aug_state[1] == 1.0)
        assert stone_coords.shape == (1, 2)
        sr, sc = int(stone_coords[0, 0]), int(stone_coords[0, 1])
        policy_action = int(np.argmax(aug_policy))
        assert divmod(policy_action, 15) == (sr, sc)
        seen_positions.add((sr, sc))

    # (2, 5) 非對角線也非中心點，D4 群下應產生 8 個彼此相異的位置
    assert len(seen_positions) == 8
