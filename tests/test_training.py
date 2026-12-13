"""訓練管線（ReplayBuffer、SelfPlayWorker、Trainer、Arena）與即時網頁儀表板整合測試。"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

from gomoku.config import (
    AppConfig,
    ArenaConfig,
    GameConfig,
    MCTSConfig,
    ModelConfig,
    ProjectConfig,
    SelfPlayConfig,
    TrainingConfig,
)
from gomoku.env.board import GomokuBoard
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet
from gomoku.training.arena import Arena
from gomoku.training.replay_buffer import ReplayBuffer, TrainingSample
from gomoku.training.self_play import SelfPlayWorker
from gomoku.training.trainer import Trainer
from gomoku.ui.cli import CLIPlayerApp
from gomoku.ui.monitor import TrainingMonitor
from gomoku.ui.web.server import WebDashboardServer


def _tiny_config(tmp_path: Path, device: str = "cpu") -> AppConfig:
    return AppConfig(
        project=ProjectConfig(
            name="gomoku-test",
            checkpoint_dir=str(tmp_path / "ckpt"),
            data_dir=str(tmp_path / "data"),
            log_dir=str(tmp_path / "logs"),
        ),
        game=GameConfig(board_size=5, win_length=4, history_planes=2),
        model=ModelConfig(num_res_blocks=1, num_channels=16, value_hidden_dim=16),
        mcts=MCTSConfig(num_simulations=8, inference_batch_size=4, temperature_moves=4),
        self_play=SelfPlayConfig(num_parallel_games=2, games_per_iteration=2),
        training=TrainingConfig(
            device=device,
            precision="bf16" if device == "cuda" else "fp32",
            replay_buffer_size=500,
            min_buffer_size=4,
            batch_size=8,
            epochs_per_iteration=1,
            total_iterations=3,
        ),
        arena=ArenaConfig(eval_interval=1, num_eval_games=2, eval_simulations=6),
    )


def test_replay_buffer_save_load_and_symmetry(tmp_path: Path) -> None:
    buf = ReplayBuffer(max_size=100, board_size=5, use_symmetry_augmentation=True)
    samples: list[TrainingSample] = []
    for i in range(12):
        state = np.zeros((5, 5, 5), dtype=np.float32)
        state[0, 1, 2] = 1.0
        policy = np.zeros(25, dtype=np.float32)
        policy[1 * 5 + 2] = 1.0
        val = 1.0 if i % 2 == 0 else -1.0
        samples.append(TrainingSample(state=state, policy=policy, value=val))

    buf.extend(samples)
    assert len(buf) == 12

    states, policies, values = buf.sample_batch(8)
    assert states.shape == (8, 5, 5, 5)
    assert policies.shape == (8, 25)
    assert values.shape == (8,)
    assert np.allclose(policies.sum(axis=1), 1.0)

    # 每次隨機對稱後，Plane 0 棋子座標必與 policy 峰值座標完全對齊
    for i in range(8):
        stone_pos = np.argwhere(states[i, 0] == 1.0)
        assert stone_pos.shape == (1, 2)
        sr, sc = int(stone_pos[0, 0]), int(stone_pos[0, 1])
        assert divmod(int(np.argmax(policies[i])), 5) == (sr, sc)

    save_path = tmp_path / "buf.npz"
    buf.save(save_path)
    buf2 = ReplayBuffer(max_size=100, board_size=5)
    loaded = buf2.load(save_path)
    assert loaded == 12


def test_self_play_trainer_arena_and_web_dashboard(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = _tiny_config(tmp_path, device=device)

    monitor = TrainingMonitor(cfg)
    model = PolicyValueNet.from_config(cfg.game, cfg.model)
    best_model = PolicyValueNet.from_config(cfg.game, cfg.model)

    with WebDashboardServer(monitor, host="127.0.0.1", port=0) as server:
        # 1. Self-Play
        monitor.set_phase("self_play", iteration=1)
        engine = BatchedInferenceEngine(model, device=device, precision=cfg.training.precision)
        sp_worker = SelfPlayWorker(
            cfg,
            engine,
            monitor=monitor,
            rng=np.random.default_rng(1),
            show_progress=False,
        )
        samples, sp_stats = sp_worker.generate_games(num_games=2, iteration=1)
        assert sp_stats.games_played == 2
        assert len(samples) > 0
        monitor.record_self_play_iteration(
            iteration=1,
            avg_length=sp_stats.avg_game_length,
            black_wins=sp_stats.black_wins,
            white_wins=sp_stats.white_wins,
            draws=sp_stats.draws,
            positions_per_sec=sp_stats.positions_per_second,
        )

        # 2. Buffer + Trainer
        buf = ReplayBuffer(max_size=500, board_size=cfg.game.board_size)
        buf.extend(samples)
        monitor.update_buffer(len(buf))

        monitor.set_phase("training", iteration=1)
        trainer = Trainer(
            cfg,
            model,
            monitor=monitor,
            enable_tensorboard=False,
            show_progress=False,
        )
        metrics = trainer.train_iteration(buf, iteration=1)
        assert np.isfinite(metrics.total_loss)
        monitor.record_training_iteration(
            iteration=1,
            total_loss=metrics.total_loss,
            policy_loss=metrics.policy_loss,
            value_loss=metrics.value_loss,
            learning_rate=metrics.learning_rate,
        )

        # Checkpoint 讀寫驗證
        ckpt_path = tmp_path / "ckpt" / "test.pt"
        trainer.save_checkpoint(ckpt_path, iteration=1)
        loaded_iter = trainer.load_checkpoint(ckpt_path)
        assert loaded_iter == 1
        trainer.close()

        # 3. Arena
        monitor.set_phase("arena", iteration=1)
        arena = Arena(
            cfg,
            monitor=monitor,
            rng=np.random.default_rng(2),
            show_progress=False,
        )
        arena_res = arena.evaluate(model, best_model, num_games=2, iteration=1)
        assert arena_res.total_games == 2
        monitor.record_arena_result(
            iteration=1,
            candidate_wins=arena_res.candidate_wins,
            best_wins=arena_res.best_wins,
            draws=arena_res.draws,
            win_rate=arena_res.candidate_win_rate,
            promoted=True,
        )

        # 4. 驗證極簡進度 Web Dashboard（無棋盤渲染，僅進度百分比與指標）
        with urllib.request.urlopen(f"{server.url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "overallPct" in html
            assert "boardCanvas" not in html

        with urllib.request.urlopen(f"{server.url}/api/state", timeout=5) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["project"] == "gomoku-test"
            assert payload["total_games_played"] == 2
            assert payload["overall_progress_pct"] > 0.0
            assert "board" not in payload
            assert payload["buffer"]["size"] == len(samples)
            assert len(payload["history"]["loss"]) == 1
            assert len(payload["history"]["arena"]) == 1

        with urllib.request.urlopen(f"{server.url}/api/events", timeout=5) as resp:
            assert resp.status == 200
            first_line = resp.readline().decode("utf-8")
            assert first_line.startswith("data: ")
            sse_data = json.loads(first_line.removeprefix("data: "))
            assert sse_data["project"] == "gomoku-test"


def test_cli_parse_coord_and_render() -> None:
    assert CLIPlayerApp.parse_coord("H8", 15) == (7, 7)
    assert CLIPlayerApp.parse_coord("A15", 15) == (0, 0)
    assert CLIPlayerApp.parse_coord("O1", 15) == (14, 14)
    assert CLIPlayerApp.parse_coord("7 7", 15) == (7, 7)
    assert CLIPlayerApp.parse_coord("Z99", 15) is None

    app = CLIPlayerApp(AppConfig())
    board = GomokuBoard(board_size=15)
    board.play(board.coord_to_action(7, 7))
    rendered = app.render(board)
    assert "◆" in rendered
    assert "A B C" in rendered


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無可用 CUDA GPU")
def test_trainer_bf16_on_15x15_default_model(tmp_path: Path) -> None:
    cfg = AppConfig(
        project=ProjectConfig(
            checkpoint_dir=str(tmp_path / "ckpt"),
            data_dir=str(tmp_path / "data"),
            log_dir=str(tmp_path / "logs"),
        ),
        training=TrainingConfig(
            device="cuda",
            precision="bf16",
            batch_size=16,
            epochs_per_iteration=1,
            total_iterations=5,
        ),
    )
    net = PolicyValueNet.from_config(cfg.game, cfg.model)
    buf = ReplayBuffer(max_size=64, board_size=15)
    rng = np.random.default_rng(42)
    for _ in range(16):
        s = rng.integers(0, 2, size=(cfg.game.input_channels, 15, 15)).astype(np.float32)
        p = rng.dirichlet(np.ones(225)).astype(np.float32)
        buf.extend([TrainingSample(state=s, policy=p, value=float(rng.choice([-1.0, 1.0])))])

    trainer = Trainer(cfg, net, enable_tensorboard=False, show_progress=False)
    metrics = trainer.train_iteration(buf, iteration=1)
    trainer.close()
    assert np.isfinite(metrics.total_loss)
    assert metrics.policy_loss > 0.0
