"""PyTorch 模型訓練器（BF16 AMP、channels_last、過擬合驗證監控與 Replay Ratio 控制）。"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from gomoku.config import AppConfig
from gomoku.model.network import PolicyValueNet
from gomoku.training.replay_buffer import ReplayBuffer, TrainingSample

if TYPE_CHECKING:
    from gomoku.ui.monitor import TrainingMonitor


@dataclass(slots=True)
class TrainMetrics:
    total_loss: float
    policy_loss: float
    value_loss: float
    learning_rate: float
    steps: int
    elapsed_seconds: float


@dataclass(slots=True)
class ValMetrics:
    """在尚未見過的新對弈樣本上量測的泛化指標（用來即時監控是否過擬合）。"""

    total_loss: float
    policy_loss: float
    value_loss: float
    policy_entropy: float
    num_samples: int


class Trainer:
    """負責 PolicyValueNet 的 AlphaZero 雙頭強化學習訓練與過擬合防禦。"""

    def __init__(
        self,
        config: AppConfig,
        model: PolicyValueNet,
        monitor: TrainingMonitor | None = None,
        enable_tensorboard: bool = True,
        show_progress: bool = True,
        continuous_mode: bool = False,
    ) -> None:
        self.config = config
        self.monitor = monitor
        self.show_progress = show_progress
        self.continuous_mode = continuous_mode

        dev_str = config.training.device
        if dev_str == "auto":
            dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        elif dev_str.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("設定使用 CUDA 但目前環境偵測不到可用 GPU")

        self.device = torch.device(dev_str)
        self._use_channels_last = self.device.type == "cuda"
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            self.model = model.to(self.device, memory_format=torch.channels_last)
        else:
            self.model = model.to(self.device)

        precision = config.training.precision
        if self.device.type == "cuda" and precision == "bf16":
            self._amp_dtype: torch.dtype | None = torch.bfloat16
            self._use_scaler = False
        elif self.device.type == "cuda" and precision == "fp16":
            self._amp_dtype = torch.float16
            self._use_scaler = True
        else:
            self._amp_dtype = None
            self._use_scaler = False

        self.scaler = torch.amp.GradScaler("cuda", enabled=self._use_scaler)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, config.training.total_iterations),
            eta_min=config.training.min_learning_rate,
        )

        self.global_step: int = 0
        self.best_generation: int = 0

        self.writer: SummaryWriter | None = None
        if enable_tensorboard:
            log_dir = Path(config.project.log_dir) / config.project.name
            log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(log_dir))

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _apply_continuous_lr_schedule(self, iteration: int) -> None:
        """持續訓練模式的階段式學習率排程（避免過早衰減至 0 或長期過高震盪）。"""
        base = self.config.training.learning_rate
        if iteration <= 40:
            lr = base
        elif iteration <= 120:
            lr = base * 0.5
        elif iteration <= 250:
            lr = base * 0.25
        elif iteration <= 365:
            lr = max(self.config.training.min_learning_rate, base * 0.1)
        elif iteration <= 430:
            lr = max(self.config.training.min_learning_rate, base * 0.05)
        elif iteration <= 495:
            lr = max(self.config.training.min_learning_rate, base * 0.025)
        elif iteration <= 550:
            lr = max(self.config.training.min_learning_rate, base * 0.02)
        else:
            lr = max(self.config.training.min_learning_rate, base * 0.01)
        self.set_learning_rate(lr)

    @torch.inference_mode()
    def evaluate_samples(
        self,
        samples: list[TrainingSample],
        max_samples: int = 2048,
    ) -> ValMetrics:
        """在未訓練過的新鮮自我對弈樣本上評估泛化 Loss 與策略熵（過擬合核心指標）。"""
        if not samples:
            return ValMetrics(0.0, 0.0, 0.0, 0.0, 0)

        subset = samples if len(samples) <= max_samples else samples[:max_samples]
        batch_size = min(256, len(subset))
        use_amp = self._amp_dtype is not None
        t_cfg = self.config.training

        self.model.eval()
        sum_pol = 0.0
        sum_val = 0.0
        sum_ent = 0.0
        count = 0

        for start in range(0, len(subset), batch_size):
            chunk = subset[start : start + batch_size]
            n = len(chunk)
            states_np = np.stack([s.state.astype(np.float32, copy=False) for s in chunk], axis=0)
            policies_np = np.stack([s.policy for s in chunk], axis=0)
            values_np = np.array([s.value for s in chunk], dtype=np.float32)

            if self._use_channels_last:
                states = torch.from_numpy(states_np).to(
                    self.device, non_blocking=True, memory_format=torch.channels_last
                )
            else:
                states = torch.from_numpy(states_np).to(self.device)
            target_policies = torch.from_numpy(policies_np).to(self.device)
            target_values = torch.from_numpy(values_np).to(self.device).unsqueeze(-1)

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self._amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                policy_logits, pred_values = self.model(states)
                log_probs = F.log_softmax(policy_logits.float(), dim=-1)
                probs = log_probs.exp()
                pol_loss = -(target_policies * log_probs).sum(dim=-1).sum()
                val_loss = F.mse_loss(pred_values.float(), target_values, reduction="sum")
                entropy = -(probs * log_probs).sum(dim=-1).sum()

            sum_pol += float(pol_loss.item())
            sum_val += float(val_loss.item())
            sum_ent += float(entropy.item())
            count += n

        avg_pol = sum_pol / max(1, count)
        avg_val = sum_val / max(1, count)
        avg_ent = sum_ent / max(1, count)
        avg_tot = avg_pol + t_cfg.value_loss_weight * avg_val
        return ValMetrics(
            total_loss=avg_tot,
            policy_loss=avg_pol,
            value_loss=avg_val,
            policy_entropy=avg_ent,
            num_samples=count,
        )

    def train_iteration(
        self,
        replay_buffer: ReplayBuffer,
        iteration: int,
        new_samples_count: int | None = None,
        replay_ratio: float = 3.0,
    ) -> TrainMetrics:
        """從 ReplayBuffer 抽樣訓練，並依新增樣本數控制更新步數以防止過擬合。"""
        t_cfg = self.config.training
        buf_len = len(replay_buffer)
        if buf_len == 0:
            raise ValueError("ReplayBuffer 為空，無法訓練")

        if self.continuous_mode:
            self._apply_continuous_lr_schedule(iteration)

        batch_size = min(t_cfg.batch_size, buf_len)
        if new_samples_count is not None and new_samples_count > 0:
            # 防過擬合關鍵：依「每筆新樣本平均重播 replay_ratio 次」動態決定訓練步數
            target_steps = int(round((new_samples_count * replay_ratio) / max(1, batch_size)))
            total_steps = max(8, min(target_steps, 160))
        else:
            steps_per_epoch = max(1, math.ceil(min(buf_len, batch_size * 32) / batch_size))
            total_steps = steps_per_epoch * t_cfg.epochs_per_iteration

        self.model.train()
        t0 = time.perf_counter()

        sum_total = 0.0
        sum_policy = 0.0
        sum_value = 0.0

        use_amp = self._amp_dtype is not None
        pbar = tqdm(
            range(1, total_steps + 1),
            desc=f"[Iter {iteration}] Training ",
            unit="step",
            disable=not self.show_progress,
            dynamic_ncols=True,
        )

        for step_idx in pbar:
            states_np, policies_np, values_np = replay_buffer.sample_batch(batch_size)

            if self._use_channels_last:
                states = torch.from_numpy(states_np).to(
                    self.device, non_blocking=True, memory_format=torch.channels_last
                )
            else:
                states = torch.from_numpy(states_np).to(self.device)
            target_policies = torch.from_numpy(policies_np).to(
                self.device, non_blocking=(self.device.type == "cuda")
            )
            target_values = torch.from_numpy(values_np).to(
                self.device, non_blocking=(self.device.type == "cuda")
            ).unsqueeze(-1)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self._amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                policy_logits, pred_values = self.model(states)
                log_probs = F.log_softmax(policy_logits.float(), dim=-1)
                policy_loss = -(target_policies * log_probs).sum(dim=-1).mean()
                value_loss = F.mse_loss(pred_values.float(), target_values)
                loss = policy_loss + t_cfg.value_loss_weight * value_loss

            if self._use_scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                if t_cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), t_cfg.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if t_cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), t_cfg.grad_clip_norm)
                self.optimizer.step()

            self.global_step += 1
            l_tot = float(loss.detach().item())
            l_pol = float(policy_loss.detach().item())
            l_val = float(value_loss.detach().item())
            sum_total += l_tot
            sum_policy += l_pol
            sum_value += l_val

            if self.writer is not None:
                self.writer.add_scalar("train/total_loss", l_tot, self.global_step)
                self.writer.add_scalar("train/policy_loss", l_pol, self.global_step)
                self.writer.add_scalar("train/value_loss", l_val, self.global_step)

            if step_idx % 4 == 0 or step_idx == total_steps:
                pbar.set_postfix(
                    loss=f"{sum_total / step_idx:.4f}",
                    p=f"{sum_policy / step_idx:.3f}",
                    v=f"{sum_value / step_idx:.3f}",
                    refresh=False,
                )
                if self.monitor is not None:
                    self.monitor.update_training_progress(
                        step=step_idx,
                        total_steps=total_steps,
                        total_loss=sum_total / step_idx,
                        policy_loss=sum_policy / step_idx,
                        value_loss=sum_value / step_idx,
                        learning_rate=self.current_lr,
                    )

        pbar.close()

        lr_used = self.current_lr
        if not self.continuous_mode:
            self.scheduler.step()
        self.model.eval()

        elapsed = max(1e-6, time.perf_counter() - t0)
        metrics = TrainMetrics(
            total_loss=sum_total / total_steps,
            policy_loss=sum_policy / total_steps,
            value_loss=sum_value / total_steps,
            learning_rate=lr_used,
            steps=total_steps,
            elapsed_seconds=elapsed,
        )

        if self.writer is not None:
            self.writer.add_scalar("iter/total_loss", metrics.total_loss, iteration)
            self.writer.add_scalar("iter/policy_loss", metrics.policy_loss, iteration)
            self.writer.add_scalar("iter/value_loss", metrics.value_loss, iteration)
            self.writer.add_scalar("iter/lr", metrics.learning_rate, iteration)
            self.writer.flush()

        return metrics

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def save_checkpoint(self, path: str | Path, iteration: int) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "iteration": iteration,
            "global_step": self.global_step,
            "best_generation": self.best_generation,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        torch.save(payload, out_path)

    def load_checkpoint(self, path: str | Path) -> int:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_generation = int(ckpt.get("best_generation", 0))
        return int(ckpt.get("iteration", 0))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
