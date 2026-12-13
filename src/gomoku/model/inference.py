"""針對 RTX 5080 最佳化的 GPU 批次推論引擎（BF16 + channels_last + 分桶 CUDA Graph）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from gomoku.model.network import PolicyValueNet

_CUDA_GRAPH_BUCKETS: tuple[int, ...] = (32, 64, 128, 256)


@dataclass(slots=True)
class _CapturedGraph:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    static_x: torch.Tensor
    static_mask: torch.Tensor
    static_priors: torch.Tensor
    static_values: torch.Tensor


class BatchedInferenceEngine:
    """將多個 MCTS 葉節點打包為 Batch 送入 GPU 推論。

    RTX 5080（Windows WDDM）最佳化：
    - 採用 `bfloat16` + `channels_last`（NHWC）。
    - 自動將推論請求對齊至固定分桶大小（32 / 64 / 128 / 256）並以 `CUDA Graph` 重播，
      徹底消除變動 Batch Size 觸發 cuDNN 反覆 autotune 與 Windows WDDM 核心啟動延遲。
    """

    def __init__(
        self,
        model: PolicyValueNet,
        device: str = "cuda",
        precision: Literal["bf16", "fp16", "fp32"] = "bf16",
        use_cuda_graph: bool = True,
    ) -> None:
        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("設定使用 CUDA 但目前環境偵測不到可用 GPU")
            resolved = device

        self.device = torch.device(resolved)
        self.precision = precision
        self._use_channels_last = self.device.type == "cuda"
        self._use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self._graphs: dict[int, _CapturedGraph] = {}

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            self.model = model.to(self.device, memory_format=torch.channels_last)
        else:
            self.model = model.to(self.device)
        self.model.eval()

        if self.device.type == "cuda" and precision == "bf16":
            self._amp_dtype: torch.dtype | None = torch.bfloat16
        elif self.device.type == "cuda" and precision == "fp16":
            self._amp_dtype = torch.float16
        elif self.device.type == "cpu" and precision == "bf16":
            self._amp_dtype = torch.bfloat16
        else:
            self._amp_dtype = None

    def _select_bucket(self, batch_size: int) -> int | None:
        for b in _CUDA_GRAPH_BUCKETS:
            if batch_size <= b:
                return b
        return None

    def _get_or_capture_graph(self, bucket: int) -> _CapturedGraph:
        cached = self._graphs.get(bucket)
        if cached is not None:
            return cached

        c = self.model.in_channels
        h = self.model.board_size
        action_size = self.model.action_size

        static_x = torch.zeros((bucket, c, h, h), dtype=torch.float32, device=self.device).to(
            memory_format=torch.channels_last
        )
        static_mask = torch.ones((bucket, action_size), dtype=torch.bool, device=self.device)

        use_amp = self._amp_dtype is not None
        amp_dtype = self._amp_dtype or torch.float32

        def _forward_body() -> tuple[torch.Tensor, torch.Tensor]:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits, vals = self.model(static_x)
            logits_f = logits.float()
            vals_f = vals.float().squeeze(-1)
            has_legal = static_mask.any(dim=-1, keepdim=True)
            masked_logits = logits_f.masked_fill(~static_mask, -1e9)
            priors = F.softmax(masked_logits, dim=-1)
            priors = torch.where(has_legal, priors, torch.zeros_like(priors))
            return priors, vals_f

        # 在側串流完成 cuDNN warmup，再擷取 CUDA Graph
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(side_stream), torch.inference_mode():
            for _ in range(3):
                _forward_body()
        torch.cuda.current_stream(device=self.device).wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            static_priors, static_values = _forward_body()

        captured = _CapturedGraph(
            batch_size=bucket,
            graph=graph,
            static_x=static_x,
            static_mask=static_mask,
            static_priors=static_priors,
            static_values=static_values,
        )
        self._graphs[bucket] = captured
        return captured

    @torch.inference_mode()
    def predict_batch(
        self,
        states: np.ndarray,
        legal_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """批次推論一組編碼後的棋盤狀態。"""
        if states.ndim != 4:
            raise ValueError(f"states 必須為 4D (B, C, H, W)，實際為 {states.shape}")
        batch_n = states.shape[0]
        if batch_n == 0:
            action_size = self.model.action_size
            return np.empty((0, action_size), dtype=np.float32), np.empty((0,), dtype=np.float32)

        # 快速路徑：CUDA Graph 固定分桶重播
        if self._use_cuda_graph:
            bucket = self._select_bucket(batch_n)
            if bucket is not None:
                cg = self._get_or_capture_graph(bucket)
                x_cpu = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
                cg.static_x[:batch_n].copy_(x_cpu, non_blocking=True)
                if legal_masks is not None:
                    m_cpu = torch.from_numpy(np.ascontiguousarray(legal_masks, dtype=np.bool_))
                    cg.static_mask[:batch_n].copy_(m_cpu, non_blocking=True)
                else:
                    cg.static_mask[:batch_n].fill_(True)

                cg.graph.replay()
                priors = cg.static_priors[:batch_n].cpu().numpy()
                values = cg.static_values[:batch_n].cpu().numpy()
                return priors, values

        # 一般路徑（CPU 或超大 Batch）
        x = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
        if self._use_channels_last:
            x = x.to(self.device, non_blocking=True, memory_format=torch.channels_last)
        else:
            x = x.to(self.device)

        use_amp = self._amp_dtype is not None
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self._amp_dtype or torch.float32,
            enabled=use_amp,
        ):
            policy_logits, values = self.model(x)

        policy_logits = policy_logits.float()
        values = values.float().squeeze(-1)

        if legal_masks is not None:
            mask_tensor = torch.from_numpy(np.ascontiguousarray(legal_masks, dtype=np.bool_)).to(
                self.device, non_blocking=self._use_channels_last
            )
            has_legal = mask_tensor.any(dim=-1, keepdim=True)
            masked_logits = policy_logits.masked_fill(~mask_tensor, -1e9)
            priors = F.softmax(masked_logits, dim=-1)
            priors = torch.where(has_legal, priors, torch.zeros_like(priors))
        else:
            priors = F.softmax(policy_logits, dim=-1)

        return priors.cpu().numpy(), values.cpu().numpy()

    def predict_single(
        self,
        state: np.ndarray,
        legal_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """單筆盤面推論的便利封裝。"""
        if state.ndim != 3:
            raise ValueError(f"state 必須為 3D (C, H, W)，實際為 {state.shape}")
        batch_mask = legal_mask[np.newaxis, :] if legal_mask is not None else None
        priors, values = self.predict_batch(state[np.newaxis, ...], legal_masks=batch_mask)
        return priors[0], float(values[0])
