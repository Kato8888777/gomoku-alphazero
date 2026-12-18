"""將訓練好的 PolicyValueNet 權重匯出為瀏覽器 ONNX Runtime Web 專用單一 ONNX 模型檔。

範例用法：
    uv run python scripts/export_onnx.py --checkpoint checkpoints/best.pt \
        --output docs/model/best_gen69.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from gomoku.config import load_config
from gomoku.model.network import PolicyValueNet


class _WebGpuFriendlyWrapper(nn.Module):
    """將已訓練完成的 V2 模型轉為 100% WebGPU 原生 ONNX 算子（數值完全等價，零改動權重）。

    - 將 `ConvTranspose2d(groups=6)` 替換為數學等價之標準 `Conv2d(groups=1)` + padding
      （因四方向 5-tap 核皆為中心對稱）。
    - 將 `BatchNorm1d`（eval 模式）折疊為單純 `Mul + Add`。
    - 將 `ReduceMean / ReduceMax` 替換為 WebGPU 高度最佳化之 `GlobalAveragePool / MaxPool`。
    """

    def __init__(self, model: PolicyValueNet) -> None:
        super().__init__()
        self.model = model
        self.board_size = model.board_size
        self.use_tactical = model.tactical_extractor is not None
        self.use_global_pool = model.use_global_pool

        if self.use_tactical:
            assert model.tactical_extractor is not None
            wl = model.tactical_extractor.win_length
            self.win_length = wl
            self.pad_w = wl - 1

            kh = torch.ones((1, 1, 1, wl), dtype=torch.float32)
            kv = torch.ones((1, 1, wl, 1), dtype=torch.float32)
            kd1 = torch.eye(wl, dtype=torch.float32).view(1, 1, wl, wl)
            kd2 = torch.flip(kd1, dims=[-1]).clone()

            def _diag6(k1: torch.Tensor) -> torch.Tensor:
                _, _, r, c = k1.shape
                w = torch.zeros((6, 6, r, c), dtype=torch.float32)
                for ch in range(6):
                    w[ch, ch] = k1[0, 0]
                return w

            self.register_buffer("kh", kh)
            self.register_buffer("kv", kv)
            self.register_buffer("kd1", kd1)
            self.register_buffer("kd2", kd2)
            self.register_buffer("kh_d6", _diag6(kh))
            self.register_buffer("kv_d6", _diag6(kv))
            self.register_buffer("kd1_d6", _diag6(kd1))
            self.register_buffer("kd2_d6", _diag6(kd2))

        if self.use_global_pool:
            bn = model.value_global_bn
            assert bn is not None and bn.running_mean is not None and bn.running_var is not None
            inv_std = torch.rsqrt(bn.running_var.detach().float() + bn.eps)
            scale = bn.weight.detach().float() * inv_std
            bias = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
            self.register_buffer("gbn_scale", scale.view(1, -1))
            self.register_buffer("gbn_bias", bias.view(1, -1))

    def _dir_counts(
        self,
        cur: torch.Tensor,
        opp: torch.Tensor,
        k1: torch.Tensor,
        kd6: torch.Tensor,
        pad: tuple[int, int],
    ) -> torch.Tensor:
        w_cur = F.conv2d(cur, k1)
        w_opp = F.conv2d(opp, k1)
        wl = self.win_length
        no_opp = (w_opp < 0.5).float()
        no_cur = (w_cur < 0.5).float()

        m4 = (w_cur > (wl - 1.5)).float() * no_opp
        o4 = (w_opp > (wl - 1.5)).float() * no_cur
        m3 = (w_cur > (wl - 2.5)).float() * (w_cur < (wl - 1.5)).float() * no_opp
        o3 = (w_opp > (wl - 2.5)).float() * (w_opp < (wl - 1.5)).float() * no_cur
        m2 = (w_cur > (wl - 3.5)).float() * (w_cur < (wl - 2.5)).float() * no_opp
        o2 = (w_opp > (wl - 3.5)).float() * (w_opp < (wl - 2.5)).float() * no_cur

        # 將 (m4,o4), (m3,o3), (m2,o2) 兩兩配對後合併，
        # 確保所有 Concat 輸入數 <= 3（低於 WebGPU 8 緩衝區上限）
        p4 = torch.cat((m4, o4), dim=1)
        p3 = torch.cat((m3, o3), dim=1)
        p2 = torch.cat((m2, o2), dim=1)
        stacked = torch.cat((p4, p3, p2), dim=1)
        return F.conv2d(stacked, kd6, padding=pad)

    def _tactical_features_with_x(self, x: torch.Tensor) -> torch.Tensor:
        cur = x[:, 0:1]
        opp = x[:, 1:2]
        empty = ((cur + opp) < 0.5).float()
        p = self.pad_w
        counts = (
            self._dir_counts(cur, opp, self.kh, self.kh_d6, (0, p))
            + self._dir_counts(cur, opp, self.kv, self.kv_d6, (p, 0))
            + self._dir_counts(cur, opp, self.kd1, self.kd1_d6, (p, p))
            + self._dir_counts(cur, opp, self.kd2, self.kd2_d6, (p, p))
        ) * empty

        # 向量化為 4 組 2 通道張量 + x = 僅 5 輸入（6 個 WebGPU Storage Buffers <= 8 上限）
        win1 = (counts[:, 0:2] > 0.5).float()
        unstop4 = (counts[:, 2:4] > 1.5).float()
        four = (counts[:, 2:4] > 0.5).float()
        three_pot = torch.clamp(counts[:, 4:6] * 0.25, 0.0, 1.0)
        return torch.cat((x, win1, unstop4, four, three_pot), dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_tactical:
            x = self._tactical_features_with_x(x)
        trunk = self.model.res_tower(self.model.stem(x))
        policy_logits = self.model.policy_head(trunk)
        if self.use_global_pool:
            assert self.model.value_conv is not None and self.model.value_fc is not None
            v_spatial = self.model.value_conv(trunk)
            v_mean = F.adaptive_avg_pool2d(trunk, 1).flatten(1)
            v_max = F.max_pool2d(trunk, kernel_size=self.board_size).flatten(1)
            v_global = torch.cat((v_mean, v_max), dim=1) * self.gbn_scale + self.gbn_bias
            value = self.model.value_fc(torch.cat((v_spatial, v_global), dim=1))
        else:
            assert self.model.value_head is not None
            value = self.model.value_head(trunk)
        return policy_logits, value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Gomoku PolicyValueNet to single-file ONNX")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("docs/model/best_gen69.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def export_model(
    config_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    opset: int = 17,
) -> dict[str, object]:
    config = load_config(config_path)
    model = PolicyValueNet.from_config(config.game, config.model).eval()

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    in_c = config.game.input_channels
    size = config.game.board_size
    dummy = torch.zeros((1, in_c, size, size), dtype=torch.float32)

    export_net: nn.Module = (
        _WebGpuFriendlyWrapper(model).eval()
        if (config.model.use_tactical_stem or config.model.use_global_pool)
        else model
    )
    torch.onnx.export(
        export_net,
        (dummy,),
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["board"],
        output_names=["policy_logits", "value"],
        dynamic_axes={
            "board": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value": {0: "batch"},
        },
        dynamo=False,
    )

    # 確保所有權重完整內嵌於單一 .onnx 檔（不產生外部 .data 檔，方便 GitHub Pages 載入）
    onnx_model = onnx.load(str(output_path), load_external_data=True)
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)

    # 驗證 ONNX Runtime 與 PyTorch 在 batch=1 與 batch=8（模擬真實 0/1 棋盤輸入）的數值一致性
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_pol_diff = 0.0
    max_val_diff = 0.0
    for bs in (1, 8):
        sample = np.zeros((bs, in_c, size, size), dtype=np.float32)
        for b in range(bs):
            stones = rng.choice(size * size, size=18, replace=False)
            for idx, s in enumerate(stones):
                r, c = divmod(int(s), size)
                sample[b, idx % 2, r, c] = 1.0
            sample[b, -1, :, :] = float(b % 2)
        with torch.inference_mode():
            pt_pol, pt_val = model(torch.from_numpy(sample))
        ort_pol, ort_val = sess.run(["policy_logits", "value"], {"board": sample})
        max_pol_diff = max(max_pol_diff, float(np.max(np.abs(pt_pol.numpy() - ort_pol))))
        max_val_diff = max(max_val_diff, float(np.max(np.abs(pt_val.numpy() - ort_val))))

    if max_pol_diff > 1e-4 or max_val_diff > 1e-4:
        raise RuntimeError(
            f"ONNX 數值驗證誤差過大：policy_diff={max_pol_diff:.2e}, value_diff={max_val_diff:.2e}"
        )

    generation = (
        int(ckpt["best_generation"])
        if isinstance(ckpt, dict) and "best_generation" in ckpt
        else None
    )
    iteration = (
        int(ckpt["iteration"])
        if isinstance(ckpt, dict) and "iteration" in ckpt
        else None
    )
    model_tag = (
        f"V2 Gen #{generation}"
        if config.model.use_tactical_stem and generation is not None
        else (f"Best Gen #{generation}" if generation is not None else output_path.stem)
    )
    arch_desc = (
        f"{config.model.num_res_blocks}B×{config.model.num_channels}C"
        + (" + 棋型特徵層" if config.model.use_tactical_stem else "")
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    meta: dict[str, object] = {
        "model_file": output_path.name,
        "model_tag": model_tag,
        "architecture": arch_desc,
        "checkpoint": checkpoint_path.name,
        "generation": generation,
        "iteration": iteration,
        "board_size": size,
        "win_length": config.game.win_length,
        "rule_variant": config.game.rule_variant,
        "history_planes": config.game.history_planes,
        "input_channels": in_c,
        "c_puct": config.mcts.c_puct,
        "size_mb": round(size_mb, 2),
        "max_policy_diff": round(max_pol_diff, 8),
        "max_value_diff": round(max_val_diff, 8),
    }
    meta_path = output_path.parent / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    args = parse_args()
    meta = export_model(args.config, args.checkpoint, args.output, opset=args.opset)
    print(
        f"ONNX 匯出成功：{args.output} ({meta['size_mb']} MB) | "
        f"Gen #{meta['generation']} (Iter {meta['iteration']}) | "
        f"max_policy_diff={meta['max_policy_diff']:.2e} | "
        f"max_value_diff={meta['max_value_diff']:.2e}"
    )


if __name__ == "__main__":
    main()
