"""極輕量、執行緒安全的訓練進度監控中心（僅記錄局數、輪數、百分比與指標）。"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

import torch

from gomoku.config import AppConfig


class TrainingMonitor:
    """集中記錄訓練輪數、對弈局數百分比、Loss、Arena 勝率與 GPU VRAM。

    不追蹤每步棋盤細節，以確保訓練階段幾乎零效能損耗。
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._version: int = 0
        self._started_at: float = time.time()

        self._phase: str = "idle"
        self._iteration: int = 0
        self._total_iterations: int = config.training.total_iterations
        self._best_generation: int = 0
        self._total_games_played: int = 0
        self._completed_iter_games: int = 0

        self._buffer_size: int = 0
        self._buffer_max: int = config.training.replay_buffer_size

        self._self_play: dict[str, Any] = {
            "games_completed": 0,
            "games_target": config.self_play.games_per_iteration,
            "progress_pct": 0.0,
            "black_wins": 0,
            "white_wins": 0,
            "draws": 0,
            "positions_per_sec": 0.0,
            "samples_collected": 0,
        }
        self._training: dict[str, Any] = {
            "step": 0,
            "total_steps": 0,
            "progress_pct": 0.0,
            "total_loss": None,
            "policy_loss": None,
            "value_loss": None,
            "learning_rate": config.training.learning_rate,
        }
        self._arena: dict[str, Any] = {
            "games_completed": 0,
            "games_target": config.arena.num_eval_games,
            "progress_pct": 0.0,
            "candidate_wins": 0,
            "best_wins": 0,
            "draws": 0,
            "win_rate_threshold": config.arena.win_rate_threshold,
        }

        self._loss_history: list[dict[str, Any]] = []
        self._arena_history: list[dict[str, Any]] = []
        self._self_play_history: list[dict[str, Any]] = []
        self._logs: deque[dict[str, str]] = deque(maxlen=80)

        size = config.game.board_size
        self.log("info", f"訓練監控已啟動：{config.project.name} ({size}×{size})")

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _bump(self) -> None:
        self._version += 1

    def log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._logs.append({"time": ts, "level": level, "message": message})
            self._bump()

    def set_phase(self, phase: str, iteration: int | None = None) -> None:
        with self._lock:
            self._phase = phase
            if iteration is not None:
                self._iteration = iteration
            if phase == "self_play":
                self._self_play["games_completed"] = 0
                self._self_play["progress_pct"] = 0.0
                self._self_play["black_wins"] = 0
                self._self_play["white_wins"] = 0
                self._self_play["draws"] = 0
                self._self_play["samples_collected"] = 0
            elif phase == "training":
                self._training["step"] = 0
                self._training["progress_pct"] = 0.0
            elif phase == "arena":
                self._arena["games_completed"] = 0
                self._arena["progress_pct"] = 0.0
                self._arena["candidate_wins"] = 0
                self._arena["best_wins"] = 0
                self._arena["draws"] = 0
            self._bump()

    def set_best_generation(self, generation: int) -> None:
        with self._lock:
            self._best_generation = generation
            self._bump()

    def update_buffer(self, size: int) -> None:
        with self._lock:
            self._buffer_size = size
            self._bump()

    def update_self_play_progress(
        self,
        games_completed: int,
        games_target: int,
        black_wins: int,
        white_wins: int,
        draws: int,
        positions_per_sec: float,
        samples_collected: int,
    ) -> None:
        pct = round(100.0 * games_completed / max(1, games_target), 1)
        with self._lock:
            self._self_play = {
                "games_completed": games_completed,
                "games_target": games_target,
                "progress_pct": pct,
                "black_wins": black_wins,
                "white_wins": white_wins,
                "draws": draws,
                "positions_per_sec": round(positions_per_sec, 1),
                "samples_collected": samples_collected,
            }
            self._total_games_played = self._completed_iter_games + games_completed
            self._bump()

    def record_self_play_iteration(
        self,
        iteration: int,
        avg_length: float,
        black_wins: int,
        white_wins: int,
        draws: int,
        positions_per_sec: float,
    ) -> None:
        games_in_iter = black_wins + white_wins + draws
        total = max(1, games_in_iter)
        with self._lock:
            self._completed_iter_games += games_in_iter
            self._total_games_played = self._completed_iter_games
            self._self_play_history.append(
                {
                    "iter": iteration,
                    "games": games_in_iter,
                    "avg_length": round(avg_length, 1),
                    "black_rate": round(black_wins / total, 3),
                    "white_rate": round(white_wins / total, 3),
                    "draw_rate": round(draws / total, 3),
                    "pos_per_sec": round(positions_per_sec, 1),
                }
            )
            self._bump()

    def update_training_progress(
        self,
        step: int,
        total_steps: int,
        total_loss: float,
        policy_loss: float,
        value_loss: float,
        learning_rate: float,
    ) -> None:
        pct = round(100.0 * step / max(1, total_steps), 1)
        with self._lock:
            self._training = {
                "step": step,
                "total_steps": total_steps,
                "progress_pct": pct,
                "total_loss": round(total_loss, 4),
                "policy_loss": round(policy_loss, 4),
                "value_loss": round(value_loss, 4),
                "learning_rate": learning_rate,
            }
            self._bump()

    def record_training_iteration(
        self,
        iteration: int,
        total_loss: float,
        policy_loss: float,
        value_loss: float,
        learning_rate: float,
    ) -> None:
        with self._lock:
            self._loss_history.append(
                {
                    "iter": iteration,
                    "total_loss": round(total_loss, 4),
                    "policy_loss": round(policy_loss, 4),
                    "value_loss": round(value_loss, 4),
                    "lr": learning_rate,
                }
            )
            self._bump()

    def update_arena_progress(
        self,
        games_completed: int,
        games_target: int,
        candidate_wins: int,
        best_wins: int,
        draws: int,
    ) -> None:
        pct = round(100.0 * games_completed / max(1, games_target), 1)
        with self._lock:
            self._arena = {
                "games_completed": games_completed,
                "games_target": games_target,
                "progress_pct": pct,
                "candidate_wins": candidate_wins,
                "best_wins": best_wins,
                "draws": draws,
                "win_rate_threshold": self.config.arena.win_rate_threshold,
            }
            self._bump()

    def record_arena_result(
        self,
        iteration: int,
        candidate_wins: int,
        best_wins: int,
        draws: int,
        win_rate: float,
        promoted: bool,
    ) -> None:
        with self._lock:
            self._arena_history.append(
                {
                    "iter": iteration,
                    "candidate_wins": candidate_wins,
                    "best_wins": best_wins,
                    "draws": draws,
                    "win_rate": round(win_rate, 4),
                    "promoted": promoted,
                }
            )
            self._bump()

    def _compute_overall_pct(self) -> float:
        total_iters = max(1, self._total_iterations)
        if self._phase == "completed":
            return 100.0
        if self._iteration <= 0:
            return 0.0

        # 將每輪細分為 Self-Play(70%) + Training(20%) + Arena(10%) 以提供平滑進度百分比
        completed_iters = max(0, self._iteration - 1)
        if self._phase == "self_play":
            sub = 0.70 * (self._self_play["progress_pct"] / 100.0)
        elif self._phase == "training":
            sub = 0.70 + 0.20 * (self._training["progress_pct"] / 100.0)
        elif self._phase == "arena":
            sub = 0.90 + 0.10 * (self._arena["progress_pct"] / 100.0)
        else:
            sub = 0.0

        return round(min(100.0, 100.0 * (completed_iters + sub) / total_iters), 1)

    def _query_gpu_stats(self) -> dict[str, Any]:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "available": True,
                "name": props.name,
                "precision": self.config.training.precision,
                "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 1),
                "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 1),
                "vram_total_mb": round(props.total_memory / (1024**2), 1),
            }
        return {
            "available": False,
            "name": "CPU",
            "precision": "fp32",
            "vram_allocated_mb": 0.0,
            "vram_reserved_mb": 0.0,
            "vram_total_mb": 0.0,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": self._version,
                "project": self.config.project.name,
                "board_size": self.config.game.board_size,
                "rule_variant": self.config.game.rule_variant,
                "model_summary": (
                    f"{self.config.model.num_res_blocks}B × {self.config.model.num_channels}C"
                    + (" SE-ResNet" if self.config.model.use_se_block else " ResNet")
                ),
                "phase": self._phase,
                "iteration": self._iteration,
                "total_iterations": self._total_iterations,
                "overall_progress_pct": self._compute_overall_pct(),
                "total_games_played": self._total_games_played,
                "best_generation": self._best_generation,
                "elapsed_seconds": round(time.time() - self._started_at, 1),
                "gpu": self._query_gpu_stats(),
                "buffer": {
                    "size": self._buffer_size,
                    "max_size": self._buffer_max,
                },
                "self_play": dict(self._self_play),
                "training": dict(self._training),
                "arena": dict(self._arena),
                "history": {
                    "loss": list(self._loss_history),
                    "arena": list(self._arena_history),
                    "self_play": list(self._self_play_history),
                },
                "logs": list(self._logs),
            }

    def snapshot_json(self) -> str:
        return json.dumps(self.snapshot(), ensure_ascii=False)
