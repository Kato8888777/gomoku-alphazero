"""V2 超人級架構單元測試（GPU 棋型特徵層、GlobalPool、D4 等變性、多樣開局與混訓自對弈）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gomoku.config import AppConfig, GameConfig, MCTSConfig, ModelConfig, load_config
from gomoku.env.board import GomokuBoard, Player
from gomoku.env.features import encode_board
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet, TacticalFeatureExtractor
from gomoku.training.arena import Arena
from gomoku.training.openings import apply_opening, generate_diverse_opening
from gomoku.training.self_play import SelfPlayWorker


def test_tactical_feature_extractor_exact_patterns_and_d4_equivariance() -> None:
    """驗證 GPU 棋型特徵層精確抓出連五、必擋四、活四／雙四與 D4 旋轉等變性。"""
    ext = TacticalFeatureExtractor(win_length=5)
    board = GomokuBoard(15, 5, "freestyle")
    # 黑在 row 7 放 4 子 (7,4..7) → (7,3) 與 (7,8) 皆為黑一步成五（對白而言為 opp_win1）
    # 白在 row 10 放 3 子 (10,5..7) → (10,4) 與 (10,8) 皆為白活四點（my_unstop4）
    for r, c in [(7, 4), (7, 5), (7, 6), (7, 7)]:
        board._cells[r * 15 + c] = int(Player.BLACK)
        board.grid[r, c] = int(Player.BLACK)
    for r, c in [(10, 5), (10, 6), (10, 7)]:
        board._cells[r * 15 + c] = int(Player.WHITE)
        board.grid[r, c] = int(Player.WHITE)
    board.current_player = Player.WHITE

    enc = encode_board(board, history_planes=4)
    x = torch.from_numpy(enc).unsqueeze(0)
    tac = ext(x)[0]  # (8, 15, 15)

    # channel 1 = opp_win1（黑成五點 (7,3) 與 (7,8)）
    assert tac[1, 7, 3].item() == 1.0
    assert tac[1, 7, 8].item() == 1.0
    assert tac[1, 7, 5].item() == 0.0  # 已有棋子處必為 0

    # channel 2 = my_unstop4（白活三兩端 (10,4) 與 (10,8) 下了成活四！）
    assert tac[2, 10, 4].item() == 1.0
    assert tac[2, 10, 8].item() == 1.0
    # 離活三 2 格的 (10,3) 只能造單跳四（channel 4 = my_four），不能造活四
    assert tac[2, 10, 3].item() == 0.0
    assert tac[4, 10, 3].item() == 1.0

    # 驗證 90 度旋轉 D4 等變性：ext(rot90(x)) == rot90(ext(x))
    x_rot = torch.rot90(x, k=1, dims=(2, 3))
    tac_rot = ext(x_rot)
    expected_rot = torch.rot90(ext(x), k=1, dims=(2, 3))
    assert torch.allclose(tac_rot, expected_rot, atol=1e-6)


def test_v2_network_forward_and_cuda_bf16() -> None:
    """驗證 V2（TacticalStem + GlobalPool）在 CPU 與 CUDA BF16 皆能正常前向與反傳。"""
    cfg = load_config("configs/v2_superhuman.yaml")
    net = PolicyValueNet.from_config(cfg.game, cfg.model)
    n_params = sum(p.numel() for p in net.parameters())
    assert 7_000_000 < n_params < 10_500_000

    x = torch.zeros((4, cfg.game.input_channels, 15, 15), dtype=torch.float32)
    x[:, 0, 7, 7] = 1.0
    x[:, 1, 6, 6] = 1.0
    net.eval()
    with torch.no_grad():
        logits, val = net(x)
    assert logits.shape == (4, 225)
    assert val.shape == (4, 1)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(val).all()
    # 嚴格防線：確認初始 Value 絕無 Tanh 飽和（必須落在 [-0.6, +0.6] 內）
    assert float(val.abs().max().item()) < 0.6

    # 驗證訓練模式下 Value Head 獲得健康非零梯度
    net.train()
    logits_tr, val_tr = net(x)
    target_v = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
    v_loss = torch.nn.functional.mse_loss(val_tr, target_v)
    v_loss.backward()
    assert net.value_fc is not None
    final_lin = net.value_fc[-2]
    assert isinstance(final_lin, torch.nn.Linear)
    assert final_lin.weight.grad is not None
    assert float(final_lin.weight.grad.abs().sum().item()) > 1e-4

    if torch.cuda.is_available():
        net_gpu = net.to("cuda", memory_format=torch.channels_last)
        x_gpu = x.to("cuda", memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, vg = net_gpu(x_gpu)
            loss = lg.float().pow(2).mean() + vg.float().pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss)


def test_diverse_openings_and_v2_self_play_arena_smoke() -> None:
    """驗證多樣化開局、HeuristicBot 混訓自對弈與對稱開局競技場皆可完整執行。"""
    rng = np.random.default_rng(777)
    seen_lengths = set()
    for _ in range(30):
        op = generate_diverse_opening(15, rng, min_moves=2, max_moves=5)
        assert 2 <= len(op) <= 5
        assert len(set(op)) == len(op)
        seen_lengths.add(len(op))
        b = GomokuBoard(15, 5, "freestyle")
        apply_opening(b, op)
        assert not b.is_terminal
    assert len(seen_lengths) >= 2

    # 迷你 9x9 V2 自對弈 + Heuristic 混訓 + 對稱開局 Arena 端對端冒煙測試
    cfg = AppConfig(
        game=GameConfig(board_size=9, win_length=5, rule_variant="freestyle", history_planes=4),
        model=ModelConfig(
            num_res_blocks=2,
            num_channels=32,
            use_se_block=True,
            use_tactical_stem=True,
            use_global_pool=True,
        ),
        mcts=MCTSConfig(num_simulations=12, inference_batch_size=4, temperature_moves=4),
    )
    cfg.self_play.num_parallel_games = 4
    cfg.self_play.games_per_iteration = 4
    cfg.self_play.fast_simulations = 6
    cfg.self_play.full_search_prob = 0.5
    cfg.self_play.opening_diversity_prob = 1.0
    cfg.self_play.heuristic_mix_prob = 0.5
    cfg.training.device = "cpu"
    cfg.training.precision = "fp32"
    cfg.arena.num_eval_games = 2
    cfg.arena.eval_simulations = 8
    cfg.arena.use_diverse_openings = True

    net = PolicyValueNet.from_config(cfg.game, cfg.model)
    eng = BatchedInferenceEngine(net, device="cpu", precision="fp32")
    sp = SelfPlayWorker(cfg, eng, show_progress=False, rng=np.random.default_rng(1))
    samples, stats = sp.generate_games(num_games=4, iteration=1)
    assert stats.games_played == 4
    assert len(samples) > 0

    arena = Arena(cfg, show_progress=False, rng=np.random.default_rng(2))
    res = arena.evaluate(net, net, num_games=2, iteration=1)
    assert res.total_games == 2


@pytest.mark.parametrize("rule_variant", ["freestyle"])
def test_v2_config_loads_cleanly(rule_variant: str) -> None:
    cfg = load_config("configs/v2_superhuman.yaml")
    assert cfg.game.rule_variant == rule_variant
    assert cfg.model.use_tactical_stem is True
    assert cfg.model.use_global_pool is True
    assert 0.5 <= cfg.self_play.opening_diversity_prob <= 1.0
    assert 0.0 < cfg.self_play.heuristic_mix_prob <= 0.25
    assert cfg.arena.use_diverse_openings is True
