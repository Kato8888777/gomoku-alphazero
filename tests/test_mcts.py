"""MCTS PUCT、Virtual Loss 批次搜尋、戰術必勝／必防與 GPU 端到端測試。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gomoku.config import MCTSConfig, load_config
from gomoku.env.board import GomokuBoard
from gomoku.mcts.node import MCTSNode
from gomoku.mcts.search import MCTS
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet


class _UniformMockEngine:
    """純測試用推論器：對所有合法動作回傳均勻先驗與價值 0.0。"""

    def predict_batch(
        self,
        states: np.ndarray,
        legal_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        batch = states.shape[0]
        action_size = states.shape[2] * states.shape[3]
        priors = np.zeros((batch, action_size), dtype=np.float32)
        if legal_masks is None:
            priors.fill(1.0 / action_size)
        else:
            for i in range(batch):
                count = int(legal_masks[i].sum())
                if count > 0:
                    priors[i, legal_masks[i]] = 1.0 / count
        values = np.zeros(batch, dtype=np.float32)
        return priors, values

    def predict_single(
        self,
        state: np.ndarray,
        legal_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        batch_mask = legal_mask[np.newaxis, :] if legal_mask is not None else None
        priors, values = self.predict_batch(state[np.newaxis, ...], legal_masks=batch_mask)
        return priors[0], float(values[0])


def _assert_zero_virtual_loss(node: MCTSNode) -> None:
    assert node.virtual_loss_count == 0
    for child in node.children.values():
        _assert_zero_virtual_loss(child)


def test_mcts_policy_validity_and_virtual_loss_cleanup() -> None:
    board = GomokuBoard(board_size=15)
    occupied = [board.coord_to_action(7, 7), board.coord_to_action(7, 8)]
    for a in occupied:
        board.play(a)

    cfg = MCTSConfig(num_simulations=64, inference_batch_size=16)
    mcts = MCTS(cfg, _UniformMockEngine(), rng=np.random.default_rng(7))  # type: ignore[arg-type]

    policy, root = mcts.search(board, add_exploration_noise=True)
    assert policy.shape == (225,)
    assert np.isclose(policy.sum(), 1.0, atol=1e-5)
    for a in occupied:
        assert policy[a] == 0.0

    # 所有節點的 Virtual Loss 在搜尋結束後必須完全歸零
    _assert_zero_virtual_loss(root)
    assert root.visit_count == cfg.num_simulations


def test_mcts_finds_immediate_winning_move() -> None:
    # 15x15 棋盤上黑棋已連四 (7,3..6)，輪到黑棋，落在 (7,7) 或 (7,2) 立即獲勝
    board = GomokuBoard(board_size=15)
    setup = [
        (7, 3), (0, 0),
        (7, 4), (0, 1),
        (7, 5), (0, 2),
        (7, 6), (0, 3),
    ]
    for r, c in setup:
        assert board.play(board.coord_to_action(r, c))

    # 即使使用完全均勻、價值為 0 的假網路，MCTS 只要搜尋夠多次也必能發現終局必勝手
    cfg = MCTSConfig(num_simulations=400, inference_batch_size=16, c_puct=1.2)
    mcts = MCTS(cfg, _UniformMockEngine(), rng=np.random.default_rng(123))  # type: ignore[arg-type]

    policy, _ = mcts.search(board, add_exploration_noise=False)
    best_action = mcts.select_action(policy, temperature=0.0)
    winning_actions = {board.coord_to_action(7, 2), board.coord_to_action(7, 7)}
    assert best_action in winning_actions


def test_mcts_blocks_immediate_opponent_win() -> None:
    # 在 5x5 (win_length=4) 棋盤上，白棋已有 3 連且僅剩 (2,3) 可四連必勝，輪到黑棋必須封堵
    board = GomokuBoard(board_size=5, win_length=4)
    setup = [
        (0, 0), (2, 0),  # B, W
        (0, 4), (2, 1),  # B, W
        (4, 0), (2, 2),  # B, W -> 白棋 (2,0)(2,1)(2,2)，僅剩 (2,3) 一步成四
    ]
    for r, c in setup:
        assert board.play(board.coord_to_action(r, c))

    cfg = MCTSConfig(num_simulations=300, inference_batch_size=8, c_puct=1.2)
    mcts = MCTS(cfg, _UniformMockEngine(), rng=np.random.default_rng(99))  # type: ignore[arg-type]

    policy, root = mcts.search(board, add_exploration_noise=False)
    best_action = mcts.select_action(policy, temperature=0.0)
    assert best_action == board.coord_to_action(2, 3)

    # 驗證子樹重用
    next_root = mcts.advance_root(root, best_action)
    assert next_root is not None
    assert next_root.parent is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無可用 CUDA GPU")
def test_mcts_end_to_end_with_cuda_bf16() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    net = PolicyValueNet.from_config(cfg.game, cfg.model)
    engine = BatchedInferenceEngine(net, device="cuda", precision="bf16")

    mcts_cfg = MCTSConfig(num_simulations=128, inference_batch_size=32)
    mcts = MCTS(mcts_cfg, engine, history_planes=cfg.game.history_planes)

    board = GomokuBoard(board_size=cfg.game.board_size)
    policy, root = mcts.search(board, add_exploration_noise=True)
    action = mcts.select_action(policy, temperature=1.0)

    assert 0 <= action < 225
    assert np.isclose(policy.sum(), 1.0, atol=1e-4)
    _assert_zero_virtual_loss(root)
