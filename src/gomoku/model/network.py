"""AlphaZero Policy-Value ResNet 架構（含 SE-Block 與雙輸出頭）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gomoku.config import GameConfig, ModelConfig


class TacticalFeatureExtractor(nn.Module):
    """GPU 原生四方向五連視窗棋型特徵提取器（零 CPU 負擔、100% D4 對稱等變且相容 ONNX）。

    從輸入張量的前兩通道 `(x[:, 0:1] = 己方, x[:, 1:2] = 對手)` 精確計算 8 張戰術威脅平面：
    - `my_win1` / `opp_win1`：一步成五／必須封堵的成五點（4-in-5 空位）
    - `my_unstop4` / `opp_unstop4`：一步成活四或雙衝四的點（>=2 個 3-in-5 重疊空位）
    - `my_four` / `opp_four`：一步成衝四的點（>=1 個 3-in-5 空位）
    - `my_three_pot` / `opp_three_pot`：活三／雙活三潛力點（2-in-5 視窗數正規化）
    """

    OUT_CHANNELS = 8

    def __init__(self, win_length: int = 5) -> None:
        super().__init__()
        self.win_length = win_length

        # 四個方向的 win_length 格直線卷積核（各重複 6 份供 grouped conv_transpose2d 使用）
        kh = torch.ones((1, 1, 1, win_length), dtype=torch.float32)
        kv = torch.ones((1, 1, win_length, 1), dtype=torch.float32)
        kd1 = torch.eye(win_length, dtype=torch.float32).view(1, 1, win_length, win_length)
        kd2 = torch.flip(kd1, dims=[-1]).clone()

        self.register_buffer("kh", kh)
        self.register_buffer("kv", kv)
        self.register_buffer("kd1", kd1)
        self.register_buffer("kd2", kd2)
        self.register_buffer("kh_g6", kh.repeat(6, 1, 1, 1))
        self.register_buffer("kv_g6", kv.repeat(6, 1, 1, 1))
        self.register_buffer("kd1_g6", kd1.repeat(6, 1, 1, 1))
        self.register_buffer("kd2_g6", kd2.repeat(6, 1, 1, 1))

    def _dir_counts(
        self,
        cur: torch.Tensor,
        opp: torch.Tensor,
        k1: torch.Tensor,
        k6: torch.Tensor,
    ) -> torch.Tensor:
        w_cur = F.conv2d(cur, k1)
        w_opp = F.conv2d(opp, k1)
        dtype = cur.dtype

        no_opp = (w_opp < 0.5).to(dtype)
        no_cur = (w_cur < 0.5).to(dtype)

        m4 = (w_cur > (self.win_length - 1.5)).to(dtype) * no_opp
        o4 = (w_opp > (self.win_length - 1.5)).to(dtype) * no_cur
        m3 = (
            (w_cur > (self.win_length - 2.5)).to(dtype)
            * (w_cur < (self.win_length - 1.5)).to(dtype)
            * no_opp
        )
        o3 = (
            (w_opp > (self.win_length - 2.5)).to(dtype)
            * (w_opp < (self.win_length - 1.5)).to(dtype)
            * no_cur
        )
        m2 = (
            (w_cur > (self.win_length - 3.5)).to(dtype)
            * (w_cur < (self.win_length - 2.5)).to(dtype)
            * no_opp
        )
        o2 = (
            (w_opp > (self.win_length - 3.5)).to(dtype)
            * (w_opp < (self.win_length - 2.5)).to(dtype)
            * no_cur
        )

        stacked = torch.cat((m4, o4, m3, o3, m2, o2), dim=1)
        return F.conv_transpose2d(stacked, k6, groups=6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur = x[:, 0:1]
        opp = x[:, 1:2]
        dtype = x.dtype
        empty = ((cur + opp) < 0.5).to(dtype)

        kh = self.kh.to(dtype)
        kv = self.kv.to(dtype)
        kd1 = self.kd1.to(dtype)
        kd2 = self.kd2.to(dtype)
        kh_g6 = self.kh_g6.to(dtype)
        kv_g6 = self.kv_g6.to(dtype)
        kd1_g6 = self.kd1_g6.to(dtype)
        kd2_g6 = self.kd2_g6.to(dtype)

        counts = (
            self._dir_counts(cur, opp, kh, kh_g6)
            + self._dir_counts(cur, opp, kv, kv_g6)
            + self._dir_counts(cur, opp, kd1, kd1_g6)
            + self._dir_counts(cur, opp, kd2, kd2_g6)
        ) * empty

        cnt_m4 = counts[:, 0:1]
        cnt_o4 = counts[:, 1:2]
        cnt_m3 = counts[:, 2:3]
        cnt_o3 = counts[:, 3:4]
        cnt_m2 = counts[:, 4:5]
        cnt_o2 = counts[:, 5:6]

        my_win1 = (cnt_m4 > 0.5).to(dtype)
        opp_win1 = (cnt_o4 > 0.5).to(dtype)
        my_unstop4 = (cnt_m3 > 1.5).to(dtype)
        opp_unstop4 = (cnt_o3 > 1.5).to(dtype)
        my_four = (cnt_m3 > 0.5).to(dtype)
        opp_four = (cnt_o3 > 0.5).to(dtype)
        my_three_pot = torch.clamp(cnt_m2 * 0.25, 0.0, 1.0)
        opp_three_pot = torch.clamp(cnt_o2 * 0.25, 0.0, 1.0)

        return torch.cat(
            (
                my_win1,
                opp_win1,
                my_unstop4,
                opp_unstop4,
                my_four,
                opp_four,
                my_three_pot,
                opp_three_pot,
            ),
            dim=1,
        )


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模組（有助於辨識五子棋全局威脅）。"""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class ResidualBlock(nn.Module):
    """標準 Conv-BN-ReLU-Conv-BN 殘差區塊（可選接 SEBlock）。"""

    def __init__(self, channels: int, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels) if use_se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.relu(out + residual)
        return out


class PolicyValueNet(nn.Module):
    """15x15 五子棋雙頭策略價值網路。

    Input:
        x: Tensor of shape (B, C, board_size, board_size)
    Output:
        policy_logits: Tensor of shape (B, board_size^2) — 未經 softmax 的落子 logits
        value: Tensor of shape (B, 1) — tanh 後落於 [-1, 1] 的當前玩家勝率估計
    """

    def __init__(
        self,
        in_channels: int,
        board_size: int = 15,
        num_res_blocks: int = 10,
        num_channels: int = 128,
        use_se_block: bool = True,
        policy_head_channels: int = 2,
        value_head_channels: int = 1,
        value_hidden_dim: int = 256,
        use_tactical_stem: bool = False,
        use_global_pool: bool = False,
        win_length: int = 5,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.board_size = board_size
        self.action_size = board_size * board_size
        self.num_res_blocks = num_res_blocks
        self.num_channels = num_channels
        self.use_se_block = use_se_block
        self.use_tactical_stem = use_tactical_stem
        self.use_global_pool = use_global_pool

        self.tactical_extractor: TacticalFeatureExtractor | None = (
            TacticalFeatureExtractor(win_length=win_length) if use_tactical_stem else None
        )
        stem_in_channels = (
            in_channels + TacticalFeatureExtractor.OUT_CHANNELS
            if use_tactical_stem
            else in_channels
        )

        # Input stem
        self.stem = nn.Sequential(
            nn.Conv2d(stem_in_channels, num_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(inplace=True),
        )

        # Residual tower
        self.res_tower = nn.Sequential(
            *(ResidualBlock(num_channels, use_se=use_se_block) for _ in range(num_res_blocks))
        )

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_channels, policy_head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(policy_head_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(policy_head_channels * self.action_size, self.action_size),
        )

        # Value head（V2 可選 KataGo 風格 Global Mean+Max Pooling 提升全局威脅估值）
        if use_global_pool:
            self.value_conv = nn.Sequential(
                nn.Conv2d(num_channels, value_head_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(value_head_channels),
                nn.ReLU(inplace=True),
                nn.Flatten(),
            )
            # 對全局平均／最大值特徵做 BatchNorm1d 正規化，避免深層殘差放大導致 Tanh 飽和死鎖
            self.value_global_bn: nn.BatchNorm1d | None = nn.BatchNorm1d(2 * num_channels)
            self.value_fc = nn.Sequential(
                nn.Linear(
                    value_head_channels * self.action_size + 2 * num_channels,
                    value_hidden_dim,
                ),
                nn.ReLU(inplace=True),
                nn.Linear(value_hidden_dim, 1),
                nn.Tanh(),
            )
            self.value_head = None
        else:
            self.value_conv = None
            self.value_global_bn = None
            self.value_fc = None
            self.value_head = nn.Sequential(
                nn.Conv2d(num_channels, value_head_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(value_head_channels),
                nn.ReLU(inplace=True),
                nn.Flatten(),
                nn.Linear(value_head_channels * self.action_size, value_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(value_hidden_dim, 1),
                nn.Tanh(),
            )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Value 最後一層接 Tanh，使用小尺度初始化確保初始輸出接近 0、梯度滿載絕不飽和
        final_val_linear = (
            self.value_fc[-2] if self.value_fc is not None else self.value_head[-2]
        )
        if isinstance(final_val_linear, nn.Linear):
            nn.init.normal_(final_val_linear.weight, mean=0.0, std=0.01)
            if final_val_linear.bias is not None:
                nn.init.zeros_(final_val_linear.bias)

    @classmethod
    def from_config(cls, game_cfg: GameConfig, model_cfg: ModelConfig) -> PolicyValueNet:
        """依據 GameConfig 與 ModelConfig 建立網路實例。"""
        return cls(
            in_channels=game_cfg.input_channels,
            board_size=game_cfg.board_size,
            num_res_blocks=model_cfg.num_res_blocks,
            num_channels=model_cfg.num_channels,
            use_se_block=model_cfg.use_se_block,
            policy_head_channels=model_cfg.policy_head_channels,
            value_head_channels=model_cfg.value_head_channels,
            value_hidden_dim=model_cfg.value_hidden_dim,
            use_tactical_stem=model_cfg.use_tactical_stem,
            use_global_pool=model_cfg.use_global_pool,
            win_length=game_cfg.win_length,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tactical_extractor is not None:
            tac = self.tactical_extractor(x)
            x = torch.cat((x, tac), dim=1)
        trunk = self.res_tower(self.stem(x))
        policy_logits = self.policy_head(trunk)
        if self.use_global_pool:
            assert (
                self.value_conv is not None
                and self.value_global_bn is not None
                and self.value_fc is not None
            )
            v_spatial = self.value_conv(trunk)
            v_mean = trunk.mean(dim=(2, 3))
            v_max = trunk.amax(dim=(2, 3))
            v_global = self.value_global_bn(torch.cat((v_mean, v_max), dim=1))
            value = self.value_fc(torch.cat((v_spatial, v_global), dim=1))
        else:
            assert self.value_head is not None
            value = self.value_head(trunk)
        return policy_logits, value
