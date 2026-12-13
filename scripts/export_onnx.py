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

from gomoku.config import load_config
from gomoku.model.network import PolicyValueNet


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

    torch.onnx.export(
        model,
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

    # 驗證 ONNX Runtime 與 PyTorch 在 batch=1 與 batch=8 的數值一致性
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_pol_diff = 0.0
    max_val_diff = 0.0
    for bs in (1, 8):
        sample = rng.standard_normal((bs, in_c, size, size)).astype(np.float32)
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
    size_mb = output_path.stat().st_size / (1024 * 1024)
    meta: dict[str, object] = {
        "model_file": output_path.name,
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
