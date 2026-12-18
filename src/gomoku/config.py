"""專案配置載入與型別化 Dataclass 定義。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass(slots=True)
class ProjectConfig:
    name: str = "gomoku-15x15-az"
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    data_dir: str = "data"
    log_dir: str = "logs"


@dataclass(slots=True)
class GameConfig:
    board_size: int = 15
    win_length: int = 5
    rule_variant: Literal["freestyle", "standard", "renju"] = "freestyle"
    history_planes: int = 4

    @property
    def action_size(self) -> int:
        return self.board_size * self.board_size

    @property
    def input_channels(self) -> int:
        """輸入特徵平面數：目前玩家棋子 + 對手棋子 + 歷史步數 + 當前輪到誰/最後一步指示。"""
        return 2 + self.history_planes + 1


@dataclass(slots=True)
class ModelConfig:
    num_res_blocks: int = 10
    num_channels: int = 128
    use_se_block: bool = True
    use_tactical_stem: bool = False
    use_global_pool: bool = False
    policy_head_channels: int = 2
    value_head_channels: int = 1
    value_hidden_dim: int = 256


@dataclass(slots=True)
class MCTSConfig:
    num_simulations: int = 400
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.15
    dirichlet_epsilon: float = 0.25
    temperature_moves: int = 20
    virtual_loss: float = 1.0
    inference_batch_size: int = 64


@dataclass(slots=True)
class SelfPlayConfig:
    num_parallel_games: int = 128
    games_per_iteration: int = 256
    use_symmetry_augmentation: bool = True
    full_search_prob: float = 0.25
    fast_simulations: int = 48
    opening_diversity_prob: float = 0.0
    opening_min_moves: int = 2
    opening_max_moves: int = 5
    heuristic_mix_prob: float = 0.0


@dataclass(slots=True)
class TrainingConfig:
    device: str = "cuda"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    use_torch_compile: bool = False
    replay_buffer_size: int = 200_000
    min_buffer_size: int = 4_096
    batch_size: int = 512
    epochs_per_iteration: int = 5
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    value_loss_weight: float = 1.0
    total_iterations: int = 200


@dataclass(slots=True)
class ArenaConfig:
    eval_interval: int = 5
    num_eval_games: int = 40
    win_rate_threshold: float = 0.55
    eval_simulations: int = 200
    use_diverse_openings: bool = False


@dataclass(slots=True)
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    arena: ArenaConfig = field(default_factory=ArenaConfig)


def load_config(path: str | Path) -> AppConfig:
    """從 YAML 檔案載入完整專案設定。"""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(
        project=ProjectConfig(**raw.get("project", {})),
        game=GameConfig(**raw.get("game", {})),
        model=ModelConfig(**raw.get("model", {})),
        mcts=MCTSConfig(**raw.get("mcts", {})),
        self_play=SelfPlayConfig(**raw.get("self_play", {})),
        training=TrainingConfig(**raw.get("training", {})),
        arena=ArenaConfig(**raw.get("arena", {})),
    )
