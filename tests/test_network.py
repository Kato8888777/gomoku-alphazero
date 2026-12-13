"""PolicyValueNet 與 BatchedInferenceEngine（含 CUDA BF16）單元測試。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gomoku.config import load_config
from gomoku.model.inference import BatchedInferenceEngine
from gomoku.model.network import PolicyValueNet


def test_policy_value_net_from_default_config() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    net = PolicyValueNet.from_config(cfg.game, cfg.model)

    x = torch.randn(4, cfg.game.input_channels, cfg.game.board_size, cfg.game.board_size)
    policy_logits, value = net(x)

    assert policy_logits.shape == (4, 225)
    assert value.shape == (4, 1)
    assert torch.isfinite(policy_logits).all()
    assert torch.isfinite(value).all()
    v_det = value.detach()
    assert float(v_det.min().item()) >= -1.0 and float(v_det.max().item()) <= 1.0


def test_policy_value_net_without_se_block() -> None:
    net = PolicyValueNet(
        in_channels=7,
        board_size=15,
        num_res_blocks=2,
        num_channels=32,
        use_se_block=False,
    )
    x = torch.randn(2, 7, 15, 15)
    policy_logits, value = net(x)
    assert policy_logits.shape == (2, 225)
    assert value.shape == (2, 1)


def test_batched_inference_cpu_masking() -> None:
    net = PolicyValueNet(in_channels=7, board_size=15, num_res_blocks=2, num_channels=32)
    engine = BatchedInferenceEngine(net, device="cpu", precision="fp32")

    states = np.random.default_rng(0).standard_normal((3, 7, 15, 15)).astype(np.float32)
    masks = np.ones((3, 225), dtype=np.bool_)
    masks[0, :100] = False
    masks[1, 50:] = False

    priors, values = engine.predict_batch(states, legal_masks=masks)
    assert priors.shape == (3, 225)
    assert values.shape == (3,)
    assert priors.dtype == np.float32
    assert values.dtype == np.float32

    # 非法位置機率應精確為 0，合法位置總和為 1
    assert np.all(priors[0, :100] == 0.0)
    assert np.all(priors[1, 50:] == 0.0)
    assert np.allclose(priors.sum(axis=1), 1.0, atol=1e-5)

    # 單筆推論與批次結果一致
    single_p, single_v = engine.predict_single(states[0], legal_mask=masks[0])
    assert np.allclose(single_p, priors[0], atol=1e-5)
    assert np.isclose(single_v, values[0], atol=1e-5)

    # 空批次處理
    empty_p, empty_v = engine.predict_batch(np.empty((0, 7, 15, 15), dtype=np.float32))
    assert empty_p.shape == (0, 225)
    assert empty_v.shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="無可用 CUDA GPU")
def test_batched_inference_cuda_bf16() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    net = PolicyValueNet.from_config(cfg.game, cfg.model)
    engine = BatchedInferenceEngine(net, device="cuda", precision="bf16")

    states = np.random.default_rng(42).standard_normal((64, 7, 15, 15)).astype(np.float32)
    masks = np.ones((64, 225), dtype=np.bool_)
    masks[:, 0] = False

    priors, values = engine.predict_batch(states, legal_masks=masks)
    assert priors.shape == (64, 225)
    assert values.shape == (64,)
    assert np.isfinite(priors).all()
    assert np.isfinite(values).all()
    assert np.all(priors[:, 0] == 0.0)
    assert np.allclose(priors.sum(axis=1), 1.0, atol=1e-4)
    assert float(values.min()) >= -1.0 and float(values.max()) <= 1.0
